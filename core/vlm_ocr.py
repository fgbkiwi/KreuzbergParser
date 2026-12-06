"""OpenAI-compatible VLM client for document-page fallback OCR.

Supports:
- NVIDIA Nemotron Parse (vLLM local) — task-specific document parser
- Qwen2.5-VL / Qwen3-VL (Ollama OpenAI endpoint) — free-form prompt
- PaddleOCR-VL (vLLM local) — task-specific document parser
- NVIDIA NIM API (optional, sends documents off-machine)

Degrades gracefully: returns None when the backend is down or times out.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import socket
import threading
import urllib.error
import urllib.request
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Endpoints that refused a connection, so a whole run does not pay one failed
# connect (and one warning) per page. Cleared by reset_vlm_health().
_unreachable: Dict[str, str] = {}

LLAMAPARSE_SYSTEM_PROMPT = """\
Você é um extrator de documentos judiciais brasileiros. Transcreva a página \
com fidelidade absoluta.

Regras:
- Preserve todos os números, datas, CNPJ, CPF, PIS e valores monetários exatamente.
- Formulários (TRCT, ficha de registro, recibo, FGTS, CNH): use \
`**rótulo**: valor` (um campo por linha). Campos numerados do TRCT no formato \
`**01 CNPJ/CEI**: ...`.
- Tabelas: HTML com <table>, <thead>, <tbody>, <th>, <td> e colspan/rowspan \
quando houver células mescladas.
- Títulos: `#` para o nome do documento, `##` para seções.
- Descreva logos, assinaturas, carimbos e QR codes entre colchetes, \
ex.: `[signature: NOME]`, `[QR Code]`.
- Não invente dados. Se um campo estiver vazio, deixe o valor em branco.
- Responda somente com o markdown/HTML da página, sem prefácio.
"""

IMAGE_DESCRIBE_SYSTEM_PROMPT = """\
Você descreve fotografias e imagens embutidas em processos judiciais \
brasileiros. Seja factual e objetivo.

Regras:
- Se a imagem contiver APENAS logotipo, brasão, selo institucional, \
assinatura isolada, código QR, código de barras, borda decorativa ou \
carimbo/folha em branco do PJe sem evidência fotográfica, responda \
exclusivamente: [IGNORAR]
- Caso contrário, descreva o que a imagem mostra: ambiente, objetos, \
estado de conservação, condições de higiene, pessoas (sem inventar nomes ou \
identidades), ações.
- Se houver texto legível na imagem (legendas, placas, rótulos), transcreva-o.
- Não invente detalhes que não estejam visíveis.
- Responda em português brasileiro, em markdown curto (1–3 parágrafos), \
sem prefácio nem conclusões jurídicas.
"""

IMAGE_DESCRIPTION_HEADING = "### Descrição da imagem"
VLM_IGNORE_SENTINEL = "[IGNORAR]"
_LAST_DESCRIBE_STATE = threading.local()

# Official Nemotron Parse 2.0 task prompt (HF model card).
NEMOTRON_PARSE_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
)

# PaddleOCR-VL task prompt (vLLM recipe). Others: "Table Recognition:",
# "Formula Recognition:", "Chart Recognition:", "Seal Recognition:".
PADDLEOCR_VL_PROMPT = "OCR:"

# One 300 DPI page is ~4300 prompt tokens; Ollama's default context is 4096.
OLLAMA_NUM_CTX = 16384
OLLAMA_PARSE_NUM_CTX = 8192
OLLAMA_DESCRIBE_NUM_CTX = 4096
VLM_PARSE_MAX_SIDE = 1600
VLM_DESCRIBE_MAX_SIDE = 768
OLLAMA_KEEP_ALIVE = "10m"
# Caption replies are short; keep generation budget modest.
OLLAMA_DESCRIBE_NUM_PREDICT = 320


def _vlm_cfg(name: str, default):
    try:
        from config import Config
    except Exception:
        Config = None  # type: ignore
    return _cfg(Config, name, default)


def _downscale_for_vlm(png_bytes: bytes, max_side: int) -> bytes:
    """Resize large rasters to bound VLM vision tokens and CLIP VRAM."""
    if not png_bytes or max_side <= 0:
        return png_bytes
    try:
        from PIL import Image

        with Image.open(io.BytesIO(png_bytes)) as img:
            if max(img.size) <= max_side:
                return png_bytes
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            else:
                img = img.copy()
            resample = (
                Image.Resampling.LANCZOS
                if hasattr(Image, "Resampling")
                else Image.LANCZOS
            )
            img.thumbnail((max_side, max_side), resample)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return png_bytes


def _is_vlm_oom_detail(detail: Optional[str]) -> bool:
    low = (detail or "").lower()
    return (
        "out of memory" in low
        or "cudamalloc" in low
        or "failed to allocate cuda" in low
    )


def _build_ollama_chat_payload(
    *,
    model: str,
    system_prompt: str,
    user_text: str,
    image_b64: str,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
) -> dict:
    return {
        "model": model,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0,
            "repeat_penalty": 1.15,
            "num_ctx": int(num_ctx),
            "num_predict": int(num_predict),
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_text,
                "images": [image_b64],
            },
        ],
    }


def _resolve_vlm_settings(
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> Tuple[str, str, str, float]:
    try:
        from config import Config
    except Exception:
        Config = None  # type: ignore

    resolved_url = (
        base_url or _cfg(Config, "VLM_BASE_URL", "http://127.0.0.1:11434/v1")
    ).rstrip("/")
    resolved_model = model or _cfg(Config, "VLM_MODEL", "qwen3-vl:8b-instruct")
    resolved_key = api_key if api_key is not None else _cfg(Config, "VLM_API_KEY", "")
    if not resolved_key:
        resolved_key = (
            os.environ.get("NVIDIA_API_KEY")
            or os.environ.get("VLM_API_KEY")
            or "ollama"
        )
    resolved_timeout = float(
        timeout_s if timeout_s is not None else _cfg(Config, "VLM_TIMEOUT_S", 90)
    )
    return resolved_url, resolved_model, resolved_key, resolved_timeout


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        if "timed out" in str(reason or "").lower():
            return True
    return "timed out" in str(exc).lower()


def _post_json_result(
    url: str,
    payload: dict,
    *,
    api_key: str,
    timeout_s: float,
    base_url: str,
    model: str,
    action_label: str,
) -> Tuple[Optional[dict], Optional[str]]:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        logger.warning("%s HTTP %s (%s): %s", action_label, exc.code, url, detail)
        return None, detail
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        if _is_timeout_error(exc):
            logger.warning(
                "%s atingiu timeout de %.1fs (%s): %s",
                action_label,
                timeout_s,
                url,
                exc,
            )
            return None, None
        _mark_unreachable(base_url, model, exc)
        return None, None

    try:
        return json.loads(raw), None
    except json.JSONDecodeError:
        logger.warning("%s returned non-JSON payload", action_label)
        return None, None


def _post_json(
    url: str,
    payload: dict,
    *,
    api_key: str,
    timeout_s: float,
    base_url: str,
    model: str,
    action_label: str,
) -> Optional[dict]:
    data, _detail = _post_json_result(
        url,
        payload,
        api_key=api_key,
        timeout_s=timeout_s,
        base_url=base_url,
        model=model,
        action_label=action_label,
    )
    return data


def parse_page_image(
    png_bytes: bytes,
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> Optional[str]:
    """Send a page raster to the configured VLM. Return markdown or None."""
    base_url, model, api_key, timeout_s = _resolve_vlm_settings(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
    )

    if not png_bytes:
        return None

    if base_url in _unreachable:
        logger.debug(
            "VLM ignorado: %s inacessível nesta execução (%s)",
            base_url,
            _unreachable[base_url],
        )
        return None

    parse_mode = _is_nemotron_parse(model)
    paddle_vl_mode = _is_paddleocr_vl(model)
    ollama_mode = _is_ollama(base_url)

    parse_max_side = int(_vlm_cfg("VLM_PARSE_MAX_SIDE", VLM_PARSE_MAX_SIDE))
    parse_num_ctx = int(_vlm_cfg("OLLAMA_PARSE_NUM_CTX", OLLAMA_PARSE_NUM_CTX))
    keep_alive = str(_vlm_cfg("OLLAMA_KEEP_ALIVE", OLLAMA_KEEP_ALIVE))

    prepared_bytes = (
        png_bytes
        if (parse_mode or paddle_vl_mode)
        else _downscale_for_vlm(png_bytes, parse_max_side)
    )
    b64 = base64.b64encode(prepared_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{b64}"
    url = f"{base_url}/chat/completions"

    if parse_mode:
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 9000,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": NEMOTRON_PARSE_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }
    elif paddle_vl_mode:
        # Task prompt only, image first; the model ignores free-form instructions.
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 4096,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": PADDLEOCR_VL_PROMPT},
                    ],
                },
            ],
        }
    elif ollama_mode:
        # Ollama's OpenAI endpoint cannot set the context size and rejects the
        # page with HTTP 400; the native API takes num_ctx per request.
        url = f"{base_url[: -len('/v1')]}/api/chat"
        payload = _build_ollama_chat_payload(
            model=model,
            system_prompt=LLAMAPARSE_SYSTEM_PROMPT,
            user_text="Transcreva esta página.",
            image_b64=b64,
            num_ctx=parse_num_ctx,
            num_predict=4096,
            keep_alive=keep_alive,
        )
    else:
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 4096,
            "messages": [
                {"role": "system", "content": LLAMAPARSE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcreva esta página."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }

    data, detail = _post_json_result(
        url,
        payload,
        api_key=api_key,
        timeout_s=timeout_s,
        base_url=base_url,
        model=model,
        action_label="VLM",
    )
    if data is None and ollama_mode and _is_vlm_oom_detail(detail):
        retry_side = max(512, parse_max_side // 2)
        retry_ctx = min(parse_num_ctx, 4096)
        logger.info(
            "VLM sem VRAM no Ollama; tentando novamente com max_side=%s num_ctx=%s",
            retry_side,
            retry_ctx,
        )
        retry_b64 = base64.b64encode(
            _downscale_for_vlm(prepared_bytes, retry_side)
        ).decode("ascii")
        retry_payload = _build_ollama_chat_payload(
            model=model,
            system_prompt=LLAMAPARSE_SYSTEM_PROMPT,
            user_text="Transcreva esta página.",
            image_b64=retry_b64,
            num_ctx=retry_ctx,
            num_predict=2048,
            keep_alive=keep_alive,
        )
        data, _ = _post_json_result(
            url,
            retry_payload,
            api_key=api_key,
            timeout_s=timeout_s,
            base_url=base_url,
            model=model,
            action_label="VLM",
        )
    if data is None:
        return None

    text = _message_text(data)
    if not text:
        return None
    if parse_mode:
        text = postprocess_nemotron_parse(text)
    return text.strip() or None


def supports_image_description(
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> bool:
    """True when the configured VLM can free-form caption photos (any non-parse VLM)."""
    _, resolved_model, _, _ = _resolve_vlm_settings(base_url=base_url, model=model)
    if _is_nemotron_parse(resolved_model) or _is_paddleocr_vl(resolved_model):
        return False
    return bool(resolved_model)


def format_image_description_block(
    description: str,
    *,
    index: Optional[int] = None,
) -> str:
    """Markdown block inserted into page text for a described figure/page.

    A single caption keeps ``### Descrição da imagem``. When several
    captions share a page, pass ``index`` (1-based) so the headings differ.
    """
    body = (description or "").strip()
    if not body:
        return ""
    if index is None or int(index) < 1:
        if body.startswith(IMAGE_DESCRIPTION_HEADING):
            return body
        return f"{IMAGE_DESCRIPTION_HEADING}\n{body}"
    heading = f"{IMAGE_DESCRIPTION_HEADING} {int(index)}"
    if (
        body == heading
        or body.startswith(heading + "\n")
        or body.startswith(heading + "\r\n")
    ):
        return body
    return f"{heading}\n{body}"


def _is_ignored_caption(text: str) -> bool:
    cleaned = (text or "").strip().upper()
    return (
        cleaned == VLM_IGNORE_SENTINEL
        or cleaned == "IGNORAR"
        or cleaned.startswith(VLM_IGNORE_SENTINEL)
    )


def was_last_describe_ignored() -> bool:
    """True when the most recent describe_image call on this thread returned [IGNORAR]."""
    return bool(getattr(_LAST_DESCRIBE_STATE, "ignored", False))


def describe_image(
    png_bytes: bytes,
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> Optional[str]:
    """Caption a photograph / figure with no usable OCR text."""
    _LAST_DESCRIBE_STATE.ignored = False
    base_url, model, api_key, timeout_s = _resolve_vlm_settings(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
    )

    if not png_bytes:
        return None
    if not supports_image_description(base_url=base_url, model=model):
        logger.debug(
            "describe_image ignorado: modelo %s não suporta caption livre",
            model,
        )
        return None

    if base_url in _unreachable:
        logger.debug(
            "VLM ignorado: %s inacessível nesta execução (%s)",
            base_url,
            _unreachable[base_url],
        )
        return None

    desc_max_side = int(_vlm_cfg("VLM_DESCRIBE_MAX_SIDE", VLM_DESCRIBE_MAX_SIDE))
    desc_num_ctx = int(_vlm_cfg("OLLAMA_DESCRIBE_NUM_CTX", OLLAMA_DESCRIBE_NUM_CTX))
    keep_alive = str(_vlm_cfg("OLLAMA_KEEP_ALIVE", OLLAMA_KEEP_ALIVE))

    prepared_bytes = _downscale_for_vlm(png_bytes, desc_max_side)
    b64 = base64.b64encode(prepared_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{b64}"
    url = f"{base_url}/chat/completions"
    ollama_mode = _is_ollama(base_url)

    if ollama_mode:
        url = f"{base_url[: -len('/v1')]}/api/chat"
        payload = _build_ollama_chat_payload(
            model=model,
            system_prompt=IMAGE_DESCRIBE_SYSTEM_PROMPT,
            user_text="Descreva esta imagem.",
            image_b64=b64,
            num_ctx=desc_num_ctx,
            num_predict=OLLAMA_DESCRIBE_NUM_PREDICT,
            keep_alive=keep_alive,
        )
    else:
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": OLLAMA_DESCRIBE_NUM_PREDICT,
            "messages": [
                {"role": "system", "content": IMAGE_DESCRIBE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Descreva esta imagem."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }

    data, detail = _post_json_result(
        url,
        payload,
        api_key=api_key,
        timeout_s=timeout_s,
        base_url=base_url,
        model=model,
        action_label="VLM describe",
    )
    if data is None and ollama_mode and _is_vlm_oom_detail(detail):
        retry_side = max(512, desc_max_side // 2)
        retry_ctx = min(desc_num_ctx, 2048)
        logger.info(
            "VLM describe sem VRAM no Ollama; tentando novamente com max_side=%s num_ctx=%s",
            retry_side,
            retry_ctx,
        )
        retry_b64 = base64.b64encode(
            _downscale_for_vlm(prepared_bytes, retry_side)
        ).decode("ascii")
        retry_payload = _build_ollama_chat_payload(
            model=model,
            system_prompt=IMAGE_DESCRIBE_SYSTEM_PROMPT,
            user_text="Descreva esta imagem.",
            image_b64=retry_b64,
            num_ctx=retry_ctx,
            num_predict=OLLAMA_DESCRIBE_NUM_PREDICT,
            keep_alive=keep_alive,
        )
        data, _ = _post_json_result(
            url,
            retry_payload,
            api_key=api_key,
            timeout_s=timeout_s,
            base_url=base_url,
            model=model,
            action_label="VLM describe",
        )
    if data is None:
        return None

    text = _message_text(data)
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if _is_ignored_caption(cleaned):
        _LAST_DESCRIBE_STATE.ignored = True
        logger.debug("VLM ignorou figura não-probatória (%s)", model)
        return None
    return cleaned


def unload_ollama_model(
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 5.0,
) -> None:
    """Best-effort unload of the Ollama model from VRAM after a batch finishes."""
    resolved_url, resolved_model, resolved_key, _ = _resolve_vlm_settings(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    if not resolved_model or not _is_ollama(resolved_url) or resolved_url in _unreachable:
        return
    url = f"{resolved_url[: -len('/v1')]}/api/chat"
    payload = {"model": resolved_model, "keep_alive": 0, "messages": []}
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if resolved_key and resolved_key != "ollama":
        headers["Authorization"] = f"Bearer {resolved_key}"
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s):
            pass
    except Exception:
        pass


def vlm_available(
    *,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 8.0,
) -> bool:
    """Cheap health check against the OpenAI-compatible `/models` endpoint.

    Default timeout is generous: cold Ollama startups often exceed 2s.
    """
    resolved_url, resolved_model, resolved_key, _ = _resolve_vlm_settings(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    url = f"{resolved_url}/models"
    headers = {}
    if resolved_key and resolved_key != "ollama":
        headers["Authorization"] = f"Bearer {resolved_key}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            ok = 200 <= response.status < 300
    except Exception as exc:
        _mark_unreachable(resolved_url, resolved_model, exc)
        return False
    if ok:
        _unreachable.pop(resolved_url, None)
    return ok


def reset_vlm_health() -> None:
    """Forget cached unreachable endpoints (call once per processing run)."""
    _unreachable.clear()


def _mark_unreachable(base_url: str, model: Optional[str], exc: BaseException) -> None:
    """Log the outage once per endpoint and skip further attempts."""
    if base_url in _unreachable:
        return
    _unreachable[base_url] = str(exc)
    logger.warning(
        "VLM indisponível em %s (%s). Nesta execução ficam desativados o "
        "fallback de formulários e a descrição de fotografias; a extração "
        "segue por template + OCR. Para habilitar: inicie o Ollama "
        "(`ollama serve`) e garanta o modelo (`ollama pull %s`), ou "
        "desmarque o VLM na interface.",
        base_url,
        exc,
        model or "qwen3-vl:8b-instruct",
    )


def postprocess_nemotron_parse(text: str) -> str:
    """Strip Nemotron Parse class/bbox control tokens, keep readable markdown."""
    out = text or ""
    out = re.sub(r"</?class_[A-Za-z0-9_]+>", "", out)
    out = re.sub(r"</?predict_[A-Za-z0-9_]+>", "", out)
    out = re.sub(r"<x_\d+>", "", out)
    out = re.sub(r"<y_\d+>", "", out)
    out = re.sub(r"</?bbox>", "", out)
    out = re.sub(r"\[(\d+(?:[.,]\d+)?),\s*(\d+(?:[.,]\d+)?),\s*(\d+(?:[.,]\d+)?),\s*(\d+(?:[.,]\d+)?)\]", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _is_nemotron_parse(model: str) -> bool:
    low = (model or "").lower()
    return "nemotron-parse" in low or "nemotron_parse" in low or "nemoretriever-parse" in low


def _is_ollama(base_url: str) -> bool:
    return ":11434" in base_url and base_url.endswith("/v1")


def _is_paddleocr_vl(model: str) -> bool:
    low = (model or "").lower()
    return "paddleocr-vl" in low or "paddleocr_vl" in low


def _message_text(data: dict) -> str:
    choices = data.get("choices") or []
    if not choices and not data.get("message"):
        return (data.get("text") or data.get("output") or "") if isinstance(data, dict) else ""
    # Ollama's native /api/chat returns the message at the top level.
    message = choices[0].get("message") or {} if choices else data["message"]
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                parts.append(item.get("text") or "")
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _cfg(config_cls, name: str, default):
    if config_cls is None:
        return default
    return getattr(config_cls, name, default)
