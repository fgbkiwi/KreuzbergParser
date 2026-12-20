"""
Parse the PJe SUMÁRIO (document index) from PDF native text.

Maps the 7-character signature ID (suffix of
"Documento assinado eletronicamente por ... - XXXXXXX") to
{titulo, tipo} from the summary table at the end of the process PDF.
"""
from __future__ import annotations

import html
import logging
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_HEX7_PATTERN = r"(?<![0-9A-Fa-f])([0-9A-Fa-f]{7})(?![0-9A-Fa-f])(?!-\d{2}\.\d{4})"
_DASH_CLASS = r"[-–—−]"
_ID_OPT_PATTERN = r"(?:id\.?\s*:?\s*)?"

SIGNATURE_ID_RE = re.compile(
    rf"(?mi)\bDocumento assinado eletronicamente por\b[^\n]*?{_DASH_CLASS}\s*{_ID_OPT_PATTERN}{_HEX7_PATTERN}"
)

_ROW_RE = re.compile(
    r"(?m)^\s*([0-9A-Fa-f]{7})\s+(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?)\s+(.*)$"
)
_MD_ROW_RE = re.compile(
    r"^\s*\|\s*([0-9A-Fa-f]{7})\s*\|\s*(\d{2}/\d{2}/\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?)\s*\|\s*([^|]*)\|\s*([^|]*)\|?\s*$"
)
_MD_CONT_ROW_RE = re.compile(
    r"^\s*\|\s*\|\s*\|\s*([^|]*)\|\s*([^|]*)\|?\s*$"
)
_MD_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
_SUMARIO_HEADING_RE = re.compile(r"(?mi)^\s*(?:#{1,6}\s*)?sum[aá]rio\s*:?\s*$")
_SUMARIO_HEADER_RE = re.compile(r"(?mi)^\s*(?:\|\s*)?id\.?\s+.*tipo\s*\|?\s*$")

# Column heuristic: Tipo usually starts around col 60+
_TIPO_COL = 60

FORCE_IMAGE_OCR_TIPOS = (
    "termo de rescisão de contrato de trabalho",
    "trct",
    "comunicação de dispensa e seguro desemprego",
    "cd/sd",
    "ficha de registro de empregado",
    "ficha de registro",
    "contracheque/recibo de salário",
    "contracheque/recibo",
    "contracheque",
    "recibo de salário",
    "extrato de fgts",
    "documento de identificação",
    "carteira de trabalho e previdência social",
    "ctps",
    # CCT/ACT: often vector-outline or scanned with a broken text layer. The
    # classifier still skips OCR when residual Portuguese text is usable.
    "convenção coletiva",
    "convencao coletiva",
    "trabalho (cct)",
    "(cct)",
    "acordo coletivo",
    "trabalho (act)",
    "(act)",
)

PETITION_TIPOS = (
    "petição inicial",
    "contestação",
    "réplica",
    "manifestação",
)

GENERIC_TIPOS = (
    "despacho",
    "intimação",
    "certidão",
    "ata da audiência",
    "documento diverso",
    "solicitação de habilitação",
)


@dataclass
class SumarioEntry:
    doc_id: str
    titulo: str
    tipo: str
    data_assinatura: Optional[str] = None

    @property
    def tipo_norm(self) -> str:
        return _normalize_tipo(self.tipo)

    def is_force_image_form(self) -> bool:
        t = self.tipo_norm
        title = _normalize_tipo(self.titulo)
        blob = f"{t} {title}"
        return any(key in blob for key in FORCE_IMAGE_OCR_TIPOS)

    def is_petition_like(self) -> bool:
        t = self.tipo_norm
        return any(key in t for key in PETITION_TIPOS)

    def is_generic(self) -> bool:
        t = self.tipo_norm
        if "documento diverso" in t:
            return True
        return any(key == t or t.startswith(key) for key in GENERIC_TIPOS)


def _normalize_tipo(tipo: str) -> str:
    text = (tipo or "").lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


_CURRENT_STAMP_START_RE = re.compile(
    r"(?i)\bdocumento\s+assinado\s+eletronicamente\s+por\b"
)
_ANY_STAMP_START_RE = re.compile(
    r"(?i)(?:\b(?:documento\s+)?assinado\s+eletronicamente\s+por\b"
    r"|\bjuntado\s+em\s*:"
    r"|\bdocumen\s*o\s+ass\s*nado\b)"
)
_STAMP_CUT_RE = re.compile(
    r"(?i)(?:https?://\S+|\bfls\.?\s*:|\bn[uú]mero\s+do\b|\bp[aá]g\.?\s*\d+)"
)
_STAMP_AFTER_DATE_ID_RE = re.compile(
    rf"(?is)\d{{2}}\s*[/.\-\s]\s*\d{{2}}\s*[/.\-\s]\s*\d{{4}}"
    rf"(?:.*?\d{{1,2}}\s*[:.,\s]\s*\d{{2}}(?:\s*[:.,\s]\s*\d{{2}})?)?"
    rf"\s*(?:{_DASH_CLASS}\s*)?{_ID_OPT_PATTERN}{_HEX7_PATTERN}"
)
_STAMP_DASH_ID_RE = re.compile(
    rf"(?i){_DASH_CLASS}\s*{_ID_OPT_PATTERN}{_HEX7_PATTERN}"
)
_FOOTER_ID_PAG_RE = re.compile(
    rf"(?i)\bid\.?\s*:?\s*{_HEX7_PATTERN}\s*{_DASH_CLASS}\s*p[aá]g\.?\s*\d+"
)

# Carimbo antigo/novo do PJe, aceitando travessão, prefixo ID e sufixo após o ID.
_STAMP_ID_RE = re.compile(
    rf"(?mi)^[^\n]*(?:\bassinado eletronicamente por\b|\bjuntado em\s*:)[^\n]*{_DASH_CLASS}\s*{_ID_OPT_PATTERN}{_HEX7_PATTERN}"
)

# Atos cujo fecho (nome e cargo do juiz) e o dispositivo citado na intimação
# não podem ser tratados como rodapé, haja quantas intimações houver.
_LETTERHEAD_PRESERVED_TIPOS = (
    "intimacao",
    "despacho",
    "decisao",
    "sentenca",
)


def _extract_id_from_stamp_span(span: str) -> Optional[str]:
    """Extract the 7-hex document ID from a single stamp span (1 or 2 lines)."""
    trimmed = _STAMP_CUT_RE.split(span or "", maxsplit=1)[0]
    date_matches = list(_STAMP_AFTER_DATE_ID_RE.finditer(trimmed))
    if date_matches:
        return date_matches[-1].group(1).lower()
    dash_matches = list(_STAMP_DASH_ID_RE.finditer(trimmed))
    if dash_matches:
        return dash_matches[-1].group(1).lower()
    return None


def _extract_stamp_ids_with_pattern(
    text: str, start_re: re.Pattern[str]
) -> List[str]:
    """Scan lines matching `start_re`, joining a single continuation line on OCR wrap."""
    lines = (text or "").splitlines()
    ids: List[str] = []
    seen = set()
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        match = start_re.search(line)
        if not match:
            i += 1
            continue
        span = line[match.start() :]
        doc_id = _extract_id_from_stamp_span(span)
        if doc_id is None and i + 1 < n:
            next_line = lines[i + 1]
            if next_line.strip() and not start_re.search(next_line):
                doc_id = _extract_id_from_stamp_span(f"{span} {next_line}")
                if doc_id is not None:
                    i += 1
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            ids.append(doc_id)
        i += 1
    return ids


def extract_signature_ids(text: str) -> List[str]:
    """IDs do carimbo atual ('Documento assinado eletronicamente por ...').

    Mantém intencionalmente fora os carimbos antigos sem 'Documento' para
    preservar a classificação de OCR em `page_classifier`.
    """
    return _extract_stamp_ids_with_pattern(text, _CURRENT_STAMP_START_RE)


def extract_stamp_document_ids(text: str) -> List[str]:
    """IDs de documento em qualquer formato de carimbo PJe (atual, antigo, OCR).

    Cobre:
    - 'Documento assinado eletronicamente por NOME, em DATA, às HORA - XXXXXXX'
    - 'Assinado eletronicamente por: NOME - DATA - XXXXXXX'
    - 'Assinado eletronicamente por: NOME - Juntado em: DATA - XXXXXXX'
    - 'Juntado em: DATA - XXXXXXX'
    - travessão/en-dash/minus, prefixo opcional ID/Id., pontuação/URL/Fls.: após o ID
    - quebra de linha em 2 linhas pelo OCR e hífen omitido após o horário
    - variante de fonte corrompida ('Documen o ass nado ... XXXXXXX')
    - rodapé 'ID. XXXXXXX - Pág. N' (antes dos carimbos completos se ambos existirem)
    """
    raw = text or ""
    stamp_ids = _extract_stamp_ids_with_pattern(raw, _ANY_STAMP_START_RE)
    stamp_set = set(stamp_ids)
    footer_ids: List[str] = []
    seen_footer = set()
    for match in _FOOTER_ID_PAG_RE.finditer(raw):
        doc_id = match.group(1).lower()
        if doc_id not in stamp_set and doc_id not in seen_footer:
            seen_footer.add(doc_id)
            footer_ids.append(doc_id)
    return footer_ids + stamp_ids


def _fold_tipo(tipo: Optional[str]) -> str:
    text = unicodedata.normalize("NFD", tipo or "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def is_letterhead_preserved_tipo(tipo: Optional[str]) -> bool:
    """Intimação e atos judiciais ficam fora do corte de timbre."""
    folded = _fold_tipo(tipo)
    if not folded:
        return False
    return any(
        folded == key or folded.startswith(key + " ") or folded.startswith(key + "(")
        for key in _LETTERHEAD_PRESERVED_TIPOS
    )


def _find_sumario_start(text: str) -> Optional[int]:
    headings = list(_SUMARIO_HEADING_RE.finditer(text))
    for m in reversed(headings):
        tail = text[m.start() :]
        if _ROW_RE.search(tail) or any(_MD_ROW_RE.match(ln) for ln in tail.splitlines()):
            return m.start()
    upper = text.upper()
    for needle in ("SUMÁRIO", "SUMARIO"):
        pos = upper.rfind(needle)
        if pos >= 0:
            tail = text[pos:]
            if _ROW_RE.search(tail) or any(_MD_ROW_RE.match(ln) for ln in tail.splitlines()):
                return pos
    headers = list(_SUMARIO_HEADER_RE.finditer(text))
    for m in reversed(headers):
        tail = text[m.start() :]
        if _ROW_RE.search(tail) or any(_MD_ROW_RE.match(ln) for ln in tail.splitlines()):
            return m.start()
    return None


def _is_tipo_suffix_continuation(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return False
    exact_suffixes = {
        "(ctps)",
        "(cct)",
        "(act)",
        "(trct)",
        "(cd/sd)",
        "poderes",
        "empregado",
        "frequência",
        "frequencia",
        "hipossuficiência",
        "hipossuficiencia",
        "habilitação",
        "habilitacao",
        "identificação",
        "identificacao",
        "de salário",
        "de salario",
        "de trabalho",
        "de trabalho (cct)",
        "de trabalho (act)",
        "previdência social",
        "previdencia social",
        "trabalho (cct)",
        "trabalho (act)",
        "trabalho e previdência social",
        "desemprego (cd/sd)",
        "de contrato de trabalho",
        "de trabalho (trct)",
    }
    return low in exact_suffixes or low.startswith(
        (
            "(ctps)",
            "(cct)",
            "(act)",
            "(trct)",
            "(cd/sd)",
            "de trabalho",
            "de salário",
            "de salario",
            "de frequência",
            "de frequencia",
            "de empregado",
            "de hipossuficiência",
            "de identificação",
            "de habilitação",
        )
    )


def parse_sumario_text(text: str) -> Dict[str, SumarioEntry]:
    """
    Parse SUMÁRIO table from pdftotext -layout output or Markdown pipe tables.

    Handles Tipo wrapped above/below the Id row (common in PJe exports).
    """
    if not text:
        return {}

    idx = _find_sumario_start(text)
    if idx is None:
        return {}

    chunk = text[idx:]
    tipo_col: Optional[int] = None
    header_match = _SUMARIO_HEADER_RE.search(chunk)
    if header_match:
        header_line = header_match.group(0)
        tm = re.search(r"(?i)\btipo\b", header_line)
        if tm and not header_line.lstrip().startswith("|"):
            tipo_col = tm.start()
        chunk = chunk[header_match.end() :]

    entries: Dict[str, SumarioEntry] = {}
    current: Optional[SumarioEntry] = None
    pending_tipo_prefix: List[str] = []

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        current.titulo = re.sub(r"\s+", " ", current.titulo).strip()
        current.tipo = re.sub(r"\s+", " ", current.tipo).strip()
        if not current.tipo:
            current.tipo = current.titulo
        entries[current.doc_id] = current
        current = None

    for raw_line in chunk.splitlines():
        # Preserve leading spaces for column detection; drop CR
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            # Blank lines delimit entries in pdftotext -layout SUMÁRIO pages,
            # keeping trailing "(CTPS)" / "Poderes" lines from leaking onward.
            flush()
            continue
        if _MD_SEP_RE.match(line):
            continue
        if _SUMARIO_HEADER_RE.match(line):
            continue
        if re.match(r"(?i)^\s*fls\.?\s*:", line):
            continue
        if re.match(r"(?i)^\s*(?:documento\s+)?assinado eletronicamente", line):
            continue
        if re.match(r"(?i)^\s*data da\s*$", line.strip()):
            continue
        if re.match(r"(?i)^\s*assinatura\s*$", line.strip()):
            continue
        if re.match(r"(?i)^\s*https?://[^\s]*pje[^\s]*\.jus\.br", line):
            continue
        if re.match(r"(?i)^\s*n[uú]mero do (?:processo|documento)\s*:", line):
            continue

        md_row = _MD_ROW_RE.match(line)
        if md_row:
            flush()
            doc_id = md_row.group(1).lower()
            data = md_row.group(2).strip()
            titulo = md_row.group(3).strip()
            tipo_from_row = md_row.group(4).strip()
            tipo_parts = list(pending_tipo_prefix)
            pending_tipo_prefix = []
            if tipo_from_row:
                tipo_parts.append(tipo_from_row)
            current = SumarioEntry(
                doc_id=doc_id,
                titulo=titulo,
                tipo=" ".join(tipo_parts).strip(),
                data_assinatura=data,
            )
            continue

        md_cont = _MD_CONT_ROW_RE.match(line)
        if md_cont and current is not None:
            t_cont = md_cont.group(1).strip()
            ty_cont = md_cont.group(2).strip()
            if t_cont:
                current.titulo = f"{current.titulo} {t_cont}".strip()
            if ty_cont:
                current.tipo = f"{current.tipo} {ty_cont}".strip()
            continue

        row = _ROW_RE.match(line)
        if row:
            flush()
            doc_id = row.group(1).lower()
            data = row.group(2).strip()
            rest = row.group(3)
            titulo, tipo_from_row = _split_rest_by_columns(rest, line, tipo_col=tipo_col)

            tipo_parts = list(pending_tipo_prefix)
            pending_tipo_prefix = []
            if tipo_from_row:
                tipo_parts.append(tipo_from_row)
            tipo = " ".join(tipo_parts).strip()

            current = SumarioEntry(
                doc_id=doc_id,
                titulo=titulo.strip(),
                tipo=tipo,
                data_assinatura=data,
            )
            continue

        stripped = line.strip()
        if not stripped:
            continue

        leading = len(line) - len(line.lstrip(" "))
        effective_tipo_col = tipo_col if tipo_col is not None else _TIPO_COL

        # Continuation line containing both titulo and tipo columns
        if current is not None and leading < 40 and re.search(r"\s{2,}", stripped):
            parts = re.split(r"\s{2,}", stripped)
            left_part = " ".join(parts[:-1]).strip()
            right_part = parts[-1].strip()
            if left_part and right_part:
                current.titulo = f"{current.titulo} {left_part}".strip()
                if _tipo_looks_truncated(current.tipo) or _is_tipo_suffix_continuation(
                    right_part
                ):
                    current.tipo = f"{current.tipo} {right_part}".strip()
                else:
                    pending_tipo_prefix.append(right_part)
                continue

        # Continuation / wrap lines (no Id)
        if current is not None and (
            _is_tipo_suffix_continuation(stripped)
            or (
                _tipo_looks_truncated(current.tipo)
                and (leading >= 40 or _looks_like_tipo_phrase(stripped))
            )
        ):
            # Finish a wrapped/truncated tipo (e.g. "Documento de" + "Identificação", or "(CTPS)")
            current.tipo = f"{current.tipo} {stripped}".strip()
            continue

        if current is not None and leading < effective_tipo_col and not _looks_like_tipo_phrase(stripped):
            # Documento title wrap under middle column
            current.titulo = f"{current.titulo} {stripped}".strip()
            continue

        # Otherwise: tipo prefix for the NEXT Id row (even if current exists
        # and its tipo is already complete — e.g. "Documento de" before CNH).
        pending_tipo_prefix.append(stripped)

    flush()
    # If page-break left a dangling tipo prefix without consuming it, ignore
    logger.info("SUMÁRIO parseado: %s documentos", len(entries))
    return entries


def _split_rest_by_columns(
    rest: str, full_line: str, tipo_col: Optional[int] = None
) -> Tuple[str, str]:
    """
    Split the part after date into titulo (left) and tipo (right).

    Prefers splitting on 2+ spaces so words are never cut mid-character,
    falling back to column offset only when there is no visual gap.
    """
    stripped = rest.strip()
    parts = re.split(r"\s{2,}", stripped)
    if len(parts) >= 2:
        return " ".join(parts[:-1]).strip(), parts[-1].strip()

    # Fallback when titulo touches tipo with a single space and spans past tipo_col
    col = tipo_col if tipo_col is not None else _TIPO_COL
    idx = full_line.find(rest)
    if idx >= 0:
        rel_tipo = col - idx
        if 0 < rel_tipo < len(rest):
            # Snap to nearest whitespace so we don't slice mid-word
            space_left = rest.rfind(" ", 0, rel_tipo + 1)
            space_right = rest.find(" ", rel_tipo)
            if space_left > 0 and (
                space_right < 0 or (rel_tipo - space_left) <= (space_right - rel_tipo)
            ):
                cut = space_left
            elif space_right > 0:
                cut = space_right
            else:
                cut = rel_tipo
            left = rest[:cut].strip()
            right = rest[cut:].strip()
            if right:
                return left, right
    return stripped, ""


def _looks_like_tipo_phrase(text: str) -> bool:
    low = text.lower().strip()
    phrases = (
        "documento de",
        "identificação",
        "declaração de",
        "hipossuficiência",
        "carteira de trabalho",
        "previdência social",
        "(ctps)",
        "convenção coletiva",
        "trabalho (cct)",
        "trabalho (act)",
        "ficha de registro",
        "empregado",
        "cartão de",
        "ponto/controle",
        "frequência",
        "contracheque",
        "recibo",
        "de salário",
        "termo de rescisão",
        "contrato de trabalho",
        "(trct)",
        "comunicação de",
        "dispensa e seguro",
        "desemprego (cd/sd)",
        "acordo coletivo",
        "solicitação de",
        "habilitação",
        "substabelecimento",
        "com reserva de",
        "poderes",
    )
    return any(p in low for p in phrases) or (
        len(low.split()) <= 4 and leading_tipo_word(low)
    )


def leading_tipo_word(low: str) -> bool:
    starts = (
        "documento",
        "declaração",
        "carteira",
        "convenção",
        "ficha",
        "cartão",
        "contracheque",
        "termo",
        "comunicação",
        "dispensa",
        "desemprego",
        "acordo",
        "solicitação",
        "identificação",
        "empregado",
        "previdência",
        "trabalho",
        "recibo",
        "frequência",
        "substabelecimento",
        "poderes",
    )
    return any(low.startswith(s) for s in starts)


def _tipo_looks_truncated(tipo: str) -> bool:
    t = (tipo or "").strip().lower()
    if not t:
        return True
    trunc_ends = (
        " de",
        " do",
        " da",
        " e",
        "registro de",
        "contrato de",
        "dispensa e",
        "seguro",
        "trabalho e",
        "previdência",
        "recibo",
        "documento de",
        "comunicação de",
        "declaração de",
        "carteira de",
        "convenção coletiva de",
        "acordo coletivo de",
        "solicitação de",
        "cartão de",
        "ponto/controle de",
        "com reserva de",
    )
    return any(t.endswith(s) for s in trunc_ends)


def parse_sumario_from_pages(page_texts: Sequence[str]) -> Dict[str, SumarioEntry]:
    if not page_texts:
        return {}
    tail = page_texts[-min(80, len(page_texts)) :]
    entries = parse_sumario_text("\n\n".join(tail))
    if entries:
        return entries
    return parse_sumario_text("\n\n".join(page_texts))


def resolve_entry_for_page(
    signature_ids: Iterable[str],
    sumario: Dict[str, SumarioEntry],
) -> Optional[SumarioEntry]:
    if not sumario:
        return None
    matches: List[SumarioEntry] = []
    lower_map: Optional[Dict[str, SumarioEntry]] = None
    for doc_id in signature_ids:
        if not doc_id:
            continue
        key = str(doc_id).lower()
        entry = sumario.get(key)
        if entry is None:
            if lower_map is None:
                lower_map = {str(k).lower(): v for k, v in sumario.items()}
            entry = lower_map.get(key)
        if entry:
            matches.append(entry)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    for entry in matches:
        if entry.is_force_image_form():
            return entry
    for entry in matches:
        if not entry.is_generic() and not entry.is_petition_like():
            return entry
    for entry in matches:
        if not entry.is_generic():
            return entry
    return matches[0]


_NON_ID_PROSE_RE = re.compile(
    r"(?i)\b(?:"
    r"procura[cç][aã]o|outorgante|outorgado|tabeli[aã]o|"
    r"assembleia\s+geral|conselho\s+de\s+administra[cç][aã]o|"
    r"estatuto|diretoria|cl[aá]usula|par[aá]grafo\s+[uú]nico|"
    r"artigo\s+\d+|art\.\s*\d+|"
    r"portador[a]?\s+d[ae]\s+carteira\s+de\s+identidade|"
    r"voto\s+em\s+separado|eleitor(?:es)?|comiss[aã]o\s+eleitoral|"
    r"devolu[cç][aã]o\s+eletr[oô]nica|correios"
    r")\b"
)

_ID_PRIMARY_CUES = (
    "carteira de identidade",
    "documento de identificação",
    "documento de identificacao",
    "cédula de identidade",
    "cedula de identidade",
    "registro geral",
)

_ID_AUTHORITY_CUES = (
    "válida em todo o território nacional",
    "valida em todo o territorio nacional",
    "secretaria de seguran",
    "instituto de identifica",
    "ministério da fazenda",
    "ministerio da fazenda",
    "comprovante de inscrição",
    "comprovante de inscricao",
    "filiação",
    "filiacao",
    "naturalidade",
    "data de expedi",
    "órgão expedidor",
    "orgao expedidor",
    "lei nº 7.116",
    "lei n. 7.116",
)


def looks_like_identidade_text(text: str) -> bool:
    """True only when text resembles an actual ID document, not legal prose."""
    t = (text or "").lower().strip()
    if not t or len(t) > 1500:
        return False
    if _NON_ID_PROSE_RE.search(t):
        return False
    if not any(cue in t for cue in _ID_PRIMARY_CUES):
        return False
    if any(cue in t for cue in _ID_AUTHORITY_CUES):
        return True
    head_lines = [ln.strip() for ln in t.splitlines() if ln.strip()][:3]
    head = "\n".join(head_lines)
    header_cues = (
        "carteira de identidade",
        "cédula de identidade",
        "cedula de identidade",
        "documento de identificação",
        "documento de identificacao",
    )
    if any(cue in head for cue in header_cues):
        if not re.search(
            r"\b(?:portador[a]?|n[uú]mero\s+d[ae]|c[oó]pia\s+d[ae])\s+"
            r"(?:da\s+|de\s+)?(?:carteira|c[eé]dula|documento)",
            head,
        ):
            return True
    return False


def detect_doc_kind_from_text(text: str) -> Optional[str]:
    t = (text or "").lower()
    if not t.strip():
        return None
    # CCT/ACT first: their clauses mention TRCT, recibo, identificação, etc.
    if _looks_like_cct(t) or _looks_like_collective_clauses(t):
        return "cct"
    if _looks_like_act(t):
        return "act"
    if "termo de homologação de rescisão" in t or (
        "termo de rescisão" in t and "contrato de trabalho" in t
    ) or re.search(r"\btrct\b", t):
        return "trct"
    if "comunicação de dispensa" in t:
        return "cd_sd"
    if "requerimento" in t and "seguro" in t and "desemprego" in t:
        return "cd_sd"
    if "seguro-desemprego" in t or "seguro desemprego" in t:
        return "cd_sd"
    if "ficha de registro de empregado" in t or "ficha de registro de empregados" in t:
        return "ficha_registro"
    if "recibo de pagamento" in t or "contracheque" in t:
        return "recibo"
    if "extrato" in t and "fgts" in t:
        return "fgts"
    if "carteira nacional de habilita" in t or "senatran" in t or (
        "habilita" in t and ("cnh" in t or "driver license" in t)
    ):
        return "cnh"
    if looks_like_identidade_text(t):
        return "identidade"
    return None


def tipo_to_kind(tipo: str, titulo: str = "") -> Optional[str]:
    blob = _normalize_tipo(f"{tipo} {titulo}")
    if not blob:
        return None
    if "trct" in blob or "termo de rescisão" in blob:
        return "trct"
    if "cd/sd" in blob or "comunicação de dispensa" in blob or (
        "seguro" in blob and "desemprego" in blob
    ):
        return "cd_sd"
    if "ficha de registro" in blob:
        return "ficha_registro"
    if "contracheque" in blob or "recibo de salário" in blob or "recibo de salario" in blob:
        return "recibo"
    if "extrato de fgts" in blob or ("fgts" in blob and "extrato" in blob):
        return "fgts"
    if "documento de identificação" in blob or (
        "identificação" in blob and "documento" in blob
    ):
        return "identidade"
    if "carteira de trabalho" in blob or re.search(r"\bctps\b", blob):
        return "ctps"
    if _looks_like_cct(blob):
        return "cct"
    if _looks_like_act(blob):
        return "act"
    return None


def _looks_like_cct(text: str) -> bool:
    t = text or ""
    if re.search(r"conven[cçg][aãá]?o\s+coletiva", t):
        return True
    return bool(re.search(r"(?<![a-z0-9])cct(?![a-z0-9])", t))


def _looks_like_act(text: str) -> bool:
    t = text or ""
    if "acordo coletivo de trabalho" in t or re.search(r"trabalho\s*\(act\)", t):
        return True
    return bool(
        re.search(r"(?<![a-z0-9])act(?![a-z0-9])", t) and "coletivo" in t
    )


def _looks_like_collective_clauses(text: str) -> bool:
    """True for multi-clause CCT/ACT pages (even without the cover title)."""
    t = text or ""
    if not re.search(r"cl[aá]usula", t):
        return False
    named_clause = re.search(
        r"cl[aá]usula\s+(primeira|segunda|terceira|quarta|quinta|"
        r"sexta|s[eé]tima|oitava|nona|d[eé]cima)",
        t,
    )
    if named_clause or t.count("cláusula") + t.count("clausula") >= 2:
        return True
    return bool(
        re.search(r"par[aá]grafo\s+(primeiro|segundo|terceiro|quarto|quinto|sexto)", t)
        and re.search(r"sindicato|categoria|empregad|piso salarial|data-base", t)
    )


def load_sumario_for_pdf(
    pdf_path: Path | str,
    page_texts: Optional[Sequence[str]] = None,
) -> Dict[str, SumarioEntry]:
    from utils.pdf_pages import extract_pages_text

    if page_texts is None:
        page_texts = extract_pages_text(pdf_path)
    return parse_sumario_from_pages(page_texts)


# ---------------------------------------------------------------------------
# PDF Outline / Bookmarks (PJe native document index with exact start pages)
# ---------------------------------------------------------------------------

_OUTLINE_ITEM_RE = re.compile(r'<item\s+page="(\d+)">(.*?)</item>', re.DOTALL)
_OUTLINE_PJE_RE = re.compile(
    rf"(?s)^\s*(?:\d+\.\s*)?(?:(\d{{2}}/\d{{2}}/\d{{4}})\s*{_DASH_CLASS}\s*)?(.*?)\s*{_DASH_CLASS}\s*{_HEX7_PATTERN}\s*$"
)
_OUTLINE_TIPO_ACRONYMS = {"ctps", "cct", "act", "trct", "cd/sd"}


@dataclass
class OutlineEntry:
    page: int
    doc_id: Optional[str] = None
    tipo: Optional[str] = None
    titulo: Optional[str] = None
    data: Optional[str] = None
    is_sumario: bool = False
    is_capa: bool = False
    raw_title: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page": self.page,
            "doc_id": self.doc_id,
            "tipo": self.tipo,
            "titulo": self.titulo,
            "data": self.data,
            "is_sumario": self.is_sumario,
            "is_capa": self.is_capa,
            "raw_title": self.raw_title,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutlineEntry":
        return cls(
            page=int(data.get("page") or 0),
            doc_id=(str(data["doc_id"]).lower() if data.get("doc_id") else None),
            tipo=data.get("tipo") or None,
            titulo=data.get("titulo") or None,
            data=data.get("data") or None,
            is_sumario=bool(data.get("is_sumario")),
            is_capa=bool(data.get("is_capa")),
            raw_title=str(data.get("raw_title") or ""),
        )


def _split_outline_tipo_titulo(middle: str) -> Tuple[str, str]:
    s = re.sub(r"\s+", " ", middle or "").strip()
    if not s:
        return "", ""
    if s.endswith(")"):
        depth = 0
        open_idx = -1
        for pos in range(len(s) - 1, -1, -1):
            ch = s[pos]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    open_idx = pos
                    break
        if open_idx > 0:
            inner = s[open_idx + 1 : -1].strip()
            before = s[:open_idx].strip()
            if inner and before and inner.lower() not in _OUTLINE_TIPO_ACRONYMS:
                return before, inner
    return s, s


def parse_outline_xml(xml_text: str) -> List[OutlineEntry]:
    """Parse `<outline>` items emitted by `pdftohtml -xml` into OutlineEntry rows."""
    if not xml_text:
        return []
    start = xml_text.find("<outline>")
    end = xml_text.rfind("</outline>")
    if start < 0 or end <= start:
        return []
    block = xml_text[start : end + len("</outline>")]
    entries: List[OutlineEntry] = []
    for match in _OUTLINE_ITEM_RE.finditer(block):
        try:
            page_num = int(match.group(1))
        except ValueError:
            continue
        raw_title = re.sub(r"\s+", " ", html.unescape(match.group(2))).strip()
        if not raw_title:
            continue
        low_folded = _fold_tipo(raw_title)
        if re.search(r"(?:^|[-–—−]\s*)sumario$", low_folded):
            entries.append(
                OutlineEntry(page=page_num, is_sumario=True, raw_title=raw_title)
            )
            continue
        if re.search(r"(?:^|[-–—−]\s*)capa$", low_folded):
            entries.append(
                OutlineEntry(page=page_num, is_capa=True, raw_title=raw_title)
            )
            continue
        parsed = _OUTLINE_PJE_RE.match(raw_title)
        if parsed:
            data = parsed.group(1) or None
            middle = parsed.group(2) or ""
            doc_id = parsed.group(3).lower()
            tipo, titulo = _split_outline_tipo_titulo(middle)
            entries.append(
                OutlineEntry(
                    page=page_num,
                    doc_id=doc_id,
                    tipo=tipo or None,
                    titulo=titulo or None,
                    data=data,
                    raw_title=raw_title,
                )
            )
        else:
            entries.append(OutlineEntry(page=page_num, raw_title=raw_title))
    return entries


def extract_pdf_outline(pdf_path: Path | str) -> List[OutlineEntry]:
    """Extract PDF bookmarks via `pdftohtml -xml -f 1 -l 1` (fast, no images)."""
    from utils.poppler import poppler_tool, subprocess_kwargs

    pdftohtml = poppler_tool("pdftohtml")
    if pdftohtml is None:
        return []
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        return []
    try:
        with tempfile.TemporaryDirectory(prefix="kb_outline_") as tmp:
            stem = Path(tmp) / "out"
            subprocess.check_call(
                [
                    pdftohtml,
                    "-xml",
                    "-i",
                    "-noframes",
                    "-f",
                    "1",
                    "-l",
                    "1",
                    str(pdf_path),
                    str(stem),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **subprocess_kwargs(),
            )
            xml_path = stem.with_suffix(".xml")
            if not xml_path.is_file():
                return []
            xml_text = xml_path.read_text(encoding="utf-8", errors="replace")
            return parse_outline_xml(xml_text)
    except Exception as exc:
        logger.debug("PDF outline extraction skipped for %s: %s", pdf_path.name, exc)
        return []
