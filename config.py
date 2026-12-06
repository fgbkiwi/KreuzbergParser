"""
Simplified configuration using Kreuzberg
90% reduction in configuration complexity
"""
import os
import sys
from pathlib import Path
from enum import StrEnum


class ProcessingMode(StrEnum):
    """Processing modes optimized for different hardware"""
    GPU = "gpu"
    CPU = "cpu"
    EXPRESS = "express"
    PADDLE_GPU = "paddle_gpu"
    PADDLE_CPU = "paddle_cpu"


def is_gpu_mode(mode) -> bool:
    """True for RapidOCR GPU and PaddleOCR GPU."""
    value = mode.value if isinstance(mode, ProcessingMode) else str(mode or "")
    return value in (ProcessingMode.GPU.value, ProcessingMode.PADDLE_GPU.value)


def is_paddle_mode(mode) -> bool:
    value = mode.value if isinstance(mode, ProcessingMode) else str(mode or "")
    return value in (
        ProcessingMode.PADDLE_GPU.value,
        ProcessingMode.PADDLE_CPU.value,
    )


def paddle_gpu_supported_on_platform() -> bool:
    """Native Kreuzberg PaddleOCR CUDA needs the ort-dynamic wheel (Linux today)."""
    return sys.platform != "win32"


def processing_mode_availability(
    mode,
    *,
    gpu_suitable: bool,
) -> tuple[bool, str]:
    """Return (available, reason) for a processing mode on this machine."""
    if not isinstance(mode, ProcessingMode):
        try:
            mode = ProcessingMode(mode)
        except ValueError:
            return False, "modo desconhecido"

    if mode == ProcessingMode.PADDLE_GPU:
        if not paddle_gpu_supported_on_platform():
            return (
                False,
                "PaddleOCR GPU nativo indisponível no Windows "
                "(wheel ort-dynamic só no Linux) — use RapidOCR GPU",
            )
        if not gpu_suitable:
            return False, "GPU NVIDIA adequada não detectada"
        return True, ""

    if mode == ProcessingMode.GPU:
        if not gpu_suitable:
            return False, "GPU NVIDIA adequada não detectada"
        return True, ""

    return True, ""


def is_processing_mode_available(mode, *, gpu_suitable: bool) -> bool:
    ok, _ = processing_mode_availability(mode, gpu_suitable=gpu_suitable)
    return ok


def _package_dir() -> Path:
    """Directory that contains config.py / shipped app files."""
    return Path(__file__).resolve().parent


def _data_dir() -> Path:
    """Writable data root (tessdata, poppler, logs, temp, output).

    When installed under a read-only prefix (Program Files / ``/opt``), set
    ``KREUZBERG_PARSER_HOME`` (Windows: ``%LOCALAPPDATA%\\KreuzbergParser``;
    Linux: ``~/.local/share/KreuzbergParser``).
    """
    override = (os.environ.get("KREUZBERG_PARSER_HOME") or "").strip()
    if override:
        return Path(override)
    return _package_dir()


class Config:
    """Simplified configuration with Kreuzberg integration"""
    
    # ===== PATHS =====
    PACKAGE_DIR = _package_dir()
    BASE_DIR = _data_dir()
    TEMP_DIR = BASE_DIR / "temp"
    LOG_DIR = BASE_DIR / "logs"
    OUTPUT_DIR = BASE_DIR / "output"
    # Local tessdata for Kreuzberg's embedded Tesseract (por/eng traineddata)
    TESSDATA_DIR = BASE_DIR / "tessdata"
    TESSERACT_LANGUAGES = ("por", "eng")
    # Local Poppler binaries on Windows (pdftotext/pdfinfo/pdfimages)
    POPPLER_DIR = BASE_DIR / "poppler"
    
    # ===== KREUZBERG CONFIGURATION =====
    # Kreuzberg handles most thresholds automatically
    KREUZBERG_LANGUAGE = "por"  # Portuguese
    KREUZBERG_DETECT_TABLES = True
    KREUZBERG_EXTRACT_IMAGES = True
    KREUZBERG_LANGUAGE_DETECTION = True
    # Prefer physical PDF page boundaries over judicial "Fls.:" markers when
    # Kreuzberg does not return usable per-page content.
    USE_PHYSICAL_PAGE_EXTRACTION = True
    # Legacy threshold (pre-classifier). Prefer RESIDUAL_* below.
    MIN_NATIVE_PAGE_CHARS = 80
    # After stripping PJe stamps: residual text needed to treat page as native.
    RESIDUAL_NATIVE_CHARS = 200
    # Residual text + embedded figures → hybrid (petition with attachments).
    RESIDUAL_HYBRID_CHARS = 120
    # Image coverage vs A4 area to treat as full-page scan.
    FULL_PAGE_IMAGE_COVERAGE = 0.40
    MEDIUM_FIGURE_COVERAGE = 0.08

    # Backend-specific language code mapping
    # Example: PaddleOCR / RapidOCR use "pt" instead of Tesseract's "por" for Portuguese.
    BACKEND_LANGUAGE_MAP = {
        "paddleocr": {
            "por": "pt"
        },
        "rapidocr": {
            "por": "pt"
        }
    }
    
    # ===== OCR MODE CONFIGURATIONS =====
    # Default DPI for identity / standardized labor forms (TRCT, CD/SD, etc.)
    DPI_FORM_DEFAULT = 300
    # Broadsheet / dense tiny-print raster tiling thresholds (PaddleOCR GPU)
    OVERSIZED_TILE_MIN_SIDE = 4200
    OVERSIZED_TILE_MIN_PIXELS = 13_000_000
    DENSE_PAGE_RETILE_MIN_CHARS = 15_000

    MODE_CONFIGS = {
        ProcessingMode.GPU: {
            "backend": "rapidocr",  # GPU via RapidOCR + onnxruntime-gpu
            "use_gpu": True,
            "batch_size": 8,
            "dpi": 300,
            "dpi_form": 300,
            "dpi_screenshot": 220,
            "detect_tables": True,
            "language": "por",
            "force_ocr": False,
            "rec_batch_num": 8,
        },
        ProcessingMode.CPU: {
            "backend": "tesseract",  # Fast CPU
            "use_gpu": False,
            "dpi": 300,
            "dpi_form": 300,
            "dpi_screenshot": 220,
            "detect_tables": True,
            "language": "por",
            "force_ocr": False
        },
        ProcessingMode.EXPRESS: {
            "backend": "tesseract",
            "use_gpu": False,
            "dpi": 200,
            "dpi_form": 250,
            "dpi_screenshot": 200,
            "detect_tables": True,
            "language": "por",
            "skip_preprocessing": True,
            "force_ocr": False
        },
        ProcessingMode.PADDLE_GPU: {
            "backend": "paddleocr",
            "use_gpu": True,
            "batch_size": 8,
            "dpi": 300,
            "dpi_form": 300,
            "dpi_screenshot": 220,
            "detect_tables": True,
            "language": "por",
            "force_ocr": False,
            "model_tier": "server",
            "padding": 16,
            "rec_batch_num": 16,
            # Detection runs on a downscaled copy; recognition still crops from
            # the 300 DPI raster. Above ~1920 the server detector falls off a
            # cliff (16s/page vs 1s) without recovering more text.
            "det_limit_side_len": 1600,
            "det_limit_type": "max",
            "cudnn_conv_algo_search": "HEURISTIC",
        },
        ProcessingMode.PADDLE_CPU: {
            "backend": "paddleocr",
            "use_gpu": False,
            "batch_size": 1,
            "dpi": 300,
            "dpi_form": 300,
            "dpi_screenshot": 220,
            "detect_tables": True,
            "language": "por",
            "force_ocr": False,
            "model_tier": "mobile",
            "padding": 10,
            "rec_batch_num": 6,
            "det_limit_side_len": 960,
            "det_limit_type": "max",
        },
    }

    # ===== LETTERHEAD / FOOTER (petitions) =====
    LETTERHEAD_TOP_RATIO = 0.18
    FOOTER_BOTTOM_RATIO = 0.15
    LETTERHEAD_REPEAT_MIN_PAGES = 3

    # ===== GPU SETTINGS (RTX 5060 Ti 16GB) =====
    # CUDA device index for AccelerationConfig / PaddleOCR (override: CUDA_DEVICE_ID).
    CUDA_DEVICE_ID = int(os.environ.get("CUDA_DEVICE_ID", "0"))
    MIN_VRAM_GB = 4  # Minimum VRAM for GPU OCR modes
    # Local VLM (Ollama Qwen / vLLM): 8B VL needs ~8 GB; below this UI hides presets.
    MIN_VRAM_VLM_GB = float(os.environ.get("MIN_VRAM_VLM_GB", "8"))
    GPU_BATCH_VRAM_GB = 8  # Full page batch when VRAM is at least this
    GPU_HIGH_VRAM_GB = 12  # Use full rec_batch_num (16) at or above this
    # Single-GPU systems (no iGPU) share VRAM with monitors + local 8B VLM (~9 GB).
    VLM_COEXIST_USED_FLOOR_GB = float(os.environ.get("VLM_COEXIST_USED_FLOOR_GB", "9.0"))

    # ===== STRUCTURED FORM EXTRACTION (LlamaParse-style) =====
    # Deterministic Tesseract-TSV + geometry templates for TRCT / ficha / recibo / FGTS.
    ENABLE_TEMPLATE_EXTRACTION = True
    TEMPLATE_MIN_FILL_RATIO = 0.45
    # Parallel CPU Tesseract workers for batched template pages (0 = auto).
    TEMPLATE_WORKERS = int(os.environ.get("TEMPLATE_WORKERS", "0"))
    # Append full raw OCR text inside <details> on structured forms (off to save tokens).
    INCLUDE_RAW_OCR_DETAILS = False
    # VLM: form fallback + photograph description when OCR finds no text.
    ENABLE_VLM_FALLBACK = True
    # When VLM is on and supports free-form caption (Qwen/Ollama), describe
    # photographs / figures whose classic OCR yields little or no text.
    ENABLE_IMAGE_DESCRIPTION = True
    # Alphanumeric OCR chars below this → treat figure/page as “no usable text”.
    IMAGE_OCR_MIN_CHARS = 40
    # OpenAI-compatible endpoint. Ollama: http://127.0.0.1:11434/v1
    # vLLM Nemotron Parse: http://127.0.0.1:8000/v1
    # vLLM PaddleOCR-VL: http://127.0.0.1:8001/v1
    # NVIDIA NIM (sends documents off-machine): https://integrate.api.nvidia.com/v1
    VLM_BASE_URL = os.environ.get("VLM_BASE_URL", "http://127.0.0.1:11434/v1")
    VLM_MODEL = os.environ.get("VLM_MODEL", "qwen3-vl:8b-instruct")
    VLM_API_KEY = os.environ.get("VLM_API_KEY", os.environ.get("NVIDIA_API_KEY", ""))
    VLM_TIMEOUT_S = float(os.environ.get("VLM_TIMEOUT_S", "90"))
    VLM_DESCRIBE_MAX_SIDE = int(os.environ.get("VLM_DESCRIBE_MAX_SIDE", "768"))
    VLM_PARSE_MAX_SIDE = int(os.environ.get("VLM_PARSE_MAX_SIDE", "1600"))
    OLLAMA_DESCRIBE_NUM_CTX = int(os.environ.get("OLLAMA_DESCRIBE_NUM_CTX", "4096"))
    OLLAMA_PARSE_NUM_CTX = int(os.environ.get("OLLAMA_PARSE_NUM_CTX", "8192"))
    OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "10m")
    VLM_PRESETS = {
        "off": {
            "label": "Desligado (só templates)",
            "enabled": False,
            "requires_local_gpu": False,
            "base_url": "",
            "model": "",
        },
        "qwen": {
            "label": "Qwen2.5-VL (Ollama)",
            "enabled": True,
            "requires_local_gpu": True,
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "qwen2.5vl:7b",
        },
        "qwen3": {
            "label": "Qwen3-VL (Ollama)",
            "enabled": True,
            "requires_local_gpu": True,
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "qwen3-vl:8b-instruct",
        },
        "nemotron": {
            "label": "Nemotron Parse (vLLM)",
            "enabled": True,
            "requires_local_gpu": True,
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "nvidia/NVIDIA-Nemotron-Parse-2.0",
        },
        "paddleocr_vl": {
            "label": "PaddleOCR-VL (vLLM)",
            "enabled": True,
            "requires_local_gpu": True,
            "base_url": "http://127.0.0.1:8001/v1",
            "model": "PaddlePaddle/PaddleOCR-VL-1.6",
        },
    }
    # Per preset: substrings that let VLM_BASE_URL / VLM_MODEL override it.
    _VLM_ENV_MATCH = {
        "qwen": (("11434",), "qwen2.5"),
        "qwen3": (("11434",), "qwen3"),
        "nemotron": (("8000", "nvidia.com"), "nemotron"),
        "paddleocr_vl": (("8001",), "paddleocr-vl"),
    }
    # Filename token per preset (see vlm_model_tag).
    _VLM_FILE_TAGS = {
        "qwen": "qwen",
        "qwen3": "qwen3",
        "nemotron": "nemotron",
        "paddleocr_vl": "paddlevl",
    }
    # UI / CLI key: off | qwen | qwen3 | nemotron | paddleocr_vl
    VLM_BACKEND = os.environ.get("VLM_BACKEND", "").strip().lower()

    @classmethod
    def resolve_vlm_backend(cls, backend: str | None = None) -> str:
        key = (backend or cls.VLM_BACKEND or "").strip().lower()
        if key in cls.VLM_PRESETS:
            return key
        if not cls.ENABLE_VLM_FALLBACK:
            return "off"
        model = (cls.VLM_MODEL or "").lower()
        url = (cls.VLM_BASE_URL or "").lower()
        if "nemotron" in model or ":8000" in url:
            return "nemotron"
        if "paddleocr-vl" in model or ":8001" in url:
            return "paddleocr_vl"
        if "qwen3" in model:
            return "qwen3"
        return "qwen"

    @classmethod
    def vlm_requires_local_gpu(cls, backend: str | None = None) -> bool:
        key = cls.resolve_vlm_backend(backend)
        return bool(cls.VLM_PRESETS.get(key, {}).get("requires_local_gpu"))

    @classmethod
    def vlm_presets_available(cls, *, local_gpu_ok: bool) -> dict:
        """Presets shown in the UI; GPU-backed ones omitted without enough VRAM."""
        out = {}
        for key, preset in cls.VLM_PRESETS.items():
            if preset.get("requires_local_gpu") and not local_gpu_ok:
                continue
            out[key] = preset
        return out

    @classmethod
    def resolve_vlm_backend_for_hardware(
        cls,
        backend: str | None = None,
        *,
        local_gpu_ok: bool,
    ) -> str:
        """Like resolve_vlm_backend, but force off when GPU VLM is unavailable."""
        key = cls.resolve_vlm_backend(backend)
        if key != "off" and cls.vlm_requires_local_gpu(key) and not local_gpu_ok:
            return "off"
        if key not in cls.vlm_presets_available(local_gpu_ok=local_gpu_ok):
            return "off"
        return key

    @classmethod
    def vlm_preset(cls, backend: str | None = None) -> dict:
        key = cls.resolve_vlm_backend(backend)
        preset = dict(cls.VLM_PRESETS[key])
        preset["key"] = key
        if key != "off":
            url_marks, model_mark = cls._VLM_ENV_MATCH[key]
            if cls.VLM_BASE_URL and any(m in cls.VLM_BASE_URL for m in url_marks):
                preset["base_url"] = cls.VLM_BASE_URL
            if cls.VLM_MODEL and model_mark in cls.VLM_MODEL.lower():
                preset["model"] = cls.VLM_MODEL
        return preset

    @classmethod
    def vlm_model_tag(cls, backend: str | None = None, *, enabled: bool | None = None) -> str:
        """Filename token for the VLM in use: nemotron | qwen | qwen3 | paddlevl | nenhum."""
        if enabled is False:
            return "nenhum"
        key = cls.resolve_vlm_backend(backend)
        return cls._VLM_FILE_TAGS.get(key, "nenhum")

    @classmethod
    def run_file_suffix(
        cls,
        mode,
        vlm_backend: str | None = None,
        *,
        enable_vlm: bool | None = None,
    ) -> str:
        """e.g. gpu_nemotron, cpu_qwen, express_nenhum"""
        if isinstance(mode, ProcessingMode):
            mode_key = mode.value
        else:
            mode_key = str(mode or "cpu").strip().lower() or "cpu"
        return f"{mode_key}_{cls.vlm_model_tag(vlm_backend, enabled=enable_vlm)}"
    
    # ===== MARKDOWN SETTINGS =====
    INCLUDE_METADATA = True
    INCLUDE_PROCESSING_INFO = False  # Per-page Tipo/Device/Imagens removed from MD body
    INCLUDE_STATISTICS = True
    INCLUDE_TIMESTAMPS = True
    # Do not embed raster/figure links in the Markdown body (text-only pages)
    EMBED_IMAGES_IN_MD = False
    MD_ENCODING = 'utf-8'
    
    # ===== LOGGING =====
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_TO_FILE = True
    LOG_TO_CONSOLE = True
    
    # ===== UI SETTINGS =====
    WINDOW_WIDTH = 1140
    WINDOW_MIN_WIDTH = 920
    WINDOW_HEIGHT = 800
    WINDOW_MIN_HEIGHT = 680
    MODE_OPTIONS_PANEL_HEIGHT = 160
    LOG_STATS_PANEL_HEIGHT = 165
    WINDOW_TITLE = "Kiwi Down (Powered by Kreuzberg)"
    THEME_MODE = "light"
    USER_SETTINGS_FILE = BASE_DIR / "user_settings.json"
    
    @classmethod
    def ensure_directories(cls):
        """Create necessary directories"""
        cls.TEMP_DIR.mkdir(exist_ok=True)
        cls.LOG_DIR.mkdir(exist_ok=True)
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        cls.TESSDATA_DIR.mkdir(exist_ok=True)
        cls.POPPLER_DIR.mkdir(exist_ok=True)
    
    @classmethod
    def get_mode_config(cls, mode: ProcessingMode) -> dict:
        """Get configuration for specific processing mode"""
        base = cls.MODE_CONFIGS.get(mode, cls.MODE_CONFIGS[ProcessingMode.EXPRESS])
        return dict(base)
