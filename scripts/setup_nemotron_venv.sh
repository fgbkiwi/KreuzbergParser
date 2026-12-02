#!/usr/bin/env bash
# Create or upgrade an isolated venv for NVIDIA Nemotron Parse 2.0 + vLLM.
# Do NOT mix this with the main KreuzbergParser .venv (RapidOCR/PyTorch pins).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv-nemotron"
MODEL_ID="${NEMOTRON_MODEL_ID:-nvidia/NVIDIA-Nemotron-Parse-2.0}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"

DO_UPGRADE=0
DOWNLOAD_MODEL=1

usage() {
  cat <<'EOF'
Create or upgrade the isolated .venv-nemotron environment (vLLM + Nemotron Parse).

Usage:
  ./scripts/setup_nemotron_venv.sh                   # create venv, install packages, download model
  ./scripts/setup_nemotron_venv.sh --upgrade         # upgrade packages in existing .venv-nemotron (skips model download)
  ./scripts/setup_nemotron_venv.sh --upgrade --download-model
  ./scripts/setup_nemotron_venv.sh -h | --help
EOF
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --upgrade)
      DO_UPGRADE=1
      DOWNLOAD_MODEL=0
      shift
      ;;
    --download-model)
      DOWNLOAD_MODEL=1
      shift
      ;;
    *)
      echo "erro: opção desconhecida: $1 (tente --help)" >&2
      exit 1
      ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  echo "uv não encontrado. Instale: https://docs.astral.sh/uv/" >&2
  exit 1
fi

# Triton (vLLM) JIT-compiles CUDA helpers and needs Python.h.
PY_VER="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ ! -f "/usr/include/python${PY_VER}/Python.h" ]]; then
  echo "Falta Python.h. Instale e rode este script de novo:" >&2
  echo "  sudo apt install python${PY_VER}-dev" >&2
  exit 1
fi

if [[ "$DO_UPGRADE" -eq 1 && -x "${VENV}/bin/python" ]]; then
  echo "==> atualizando venv existente: ${VENV}"
else
  echo "==> venv: ${VENV} (${PYTHON_BIN})"
  uv venv "${VENV}" --python "${PYTHON_BIN}" --seed
fi

UPGRADE_ARGS=()
if [[ "$DO_UPGRADE" -eq 1 ]]; then
  UPGRADE_ARGS+=(--upgrade --refresh)
fi

echo "==> instalando/atualizando vLLM + dependências do Nemotron Parse (torch cu130 se possível)"
if UV_TORCH_BACKEND=cu130 uv pip install --python "${VENV}/bin/python" "${UPGRADE_ARGS[@]}" \
    vllm ninja albumentations timm open_clip_torch einops huggingface_hub accelerate; then
  echo "vLLM instalado com UV_TORCH_BACKEND=cu130"
else
  echo "UV_TORCH_BACKEND=cu130 falhou; tentando índice PyTorch cu130 + vLLM PyPI"
  uv pip install --python "${VENV}/bin/python" "${UPGRADE_ARGS[@]}" \
    torch torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu130
  uv pip install --python "${VENV}/bin/python" "${UPGRADE_ARGS[@]}" \
    vllm ninja albumentations timm open_clip_torch einops huggingface_hub accelerate \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match
fi

if [[ "$DOWNLOAD_MODEL" -eq 1 ]]; then
  echo "==> baixando pesos ${MODEL_ID} (cache Hugging Face)"
  "${VENV}/bin/python" - <<PY
from huggingface_hub import snapshot_download
path = snapshot_download("${MODEL_ID}")
print(path)
PY
fi

echo
echo "OK. Ative o servidor com:"
echo "  ${ROOT}/scripts/start_nemotron_parse.sh"
echo "Na UI do KreuzbergParser, escolha: Nemotron Parse (vLLM)"
