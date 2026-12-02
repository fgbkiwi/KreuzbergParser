#!/usr/bin/env bash
# Compila o wheel Python do Kreuzberg com suporte a GPU (PaddleOCR nativo em CUDA).
#
# Por que isso existe:
#   O wheel do PyPI é compilado com a feature Rust `ort-bundled`: o binário
#   linka um ONNX Runtime só-CPU embutido, ignora ORT_DYLIB_PATH e o crate
#   `ort` descarta o registro do CUDAExecutionProvider. Resultado: PaddleOCR
#   nativo nunca roda em GPU, mesmo com onnxruntime-gpu instalado.
#
#   Este script gera o mesmo wheel com a feature `ort-dynamic` (ort/load-dynamic):
#   o binário passa a carregar em runtime a biblioteca apontada por
#   ORT_DYLIB_PATH (a do onnxruntime-gpu instalado via uv), habilitando
#   AccelerationConfig(provider="cuda") no PaddleOCR nativo.
#   Docs: https://docs.kreuzberg.dev/reference/environment-variables/#ort_dylib_path
#
# Pré-requisitos (fora do venv):
#   - Rust (rustup): curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.95 --profile minimal
#   - cmake:        uv tool install cmake       (compila leptonica/tesseract vendorizados)
#   - g++/cc/make:  toolchain C/C++ do sistema
#
# Uso:
#   ./scripts/build_kreuzberg_gpu.sh                # usa versão de requirements.txt, compila e instala
#   ./scripts/build_kreuzberg_gpu.sh --tag v4.10.4  # tag explícita
#   ./scripts/build_kreuzberg_gpu.sh --version 4.10.4
#   ./scripts/build_kreuzberg_gpu.sh --no-install   # apenas gera o wheel em vendor/wheels/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_URL="https://github.com/kreuzberg-dev/kreuzberg-lts"
SRC_DIR="${TMPDIR:-/tmp}/kreuzberg-gpu-src"
WHEEL_DIR="${ROOT}/vendor/wheels"
DO_INSTALL=1
CLI_TAG=""

usage() {
  cat <<'EOF'
Compila o wheel Python do Kreuzberg com suporte a GPU (ort-dynamic).

Uso:
  ./scripts/build_kreuzberg_gpu.sh                # lê versão de requirements.txt, compila e instala
  ./scripts/build_kreuzberg_gpu.sh --tag vX.Y.Z   # tag git explícita
  ./scripts/build_kreuzberg_gpu.sh --version X.Y.Z
  ./scripts/build_kreuzberg_gpu.sh --no-install   # gera em vendor/wheels/ sem instalar no .venv
  ./scripts/build_kreuzberg_gpu.sh -h | --help
EOF
  exit "${1:-0}"
}

die() {
  echo "erro: $*" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage 0 ;;
    --no-install) DO_INSTALL=0; shift ;;
    --tag)
      [[ $# -ge 2 ]] || die "--tag requer um valor (ex.: v4.10.4)"
      CLI_TAG="$2"
      shift 2
      ;;
    --version)
      [[ $# -ge 2 ]] || die "--version requer um valor (ex.: 4.10.4)"
      CLI_TAG="v${2#v}"
      shift 2
      ;;
    *) die "opção desconhecida: $1 (tente --help)" ;;
  esac
done

detect_kreuzberg_tag() {
  local req_file="${ROOT}/requirements.txt"
  if [[ -f "$req_file" ]]; then
    local ver
    ver="$(grep -iE '^kreuzberg==' "$req_file" | head -n 1 | sed -E 's/^kreuzberg==([^[:space:]#;]+).*/\1/' || true)"
    if [[ -n "$ver" ]]; then
      echo "v${ver#v}"
      return 0
    fi
  fi
  echo "v4.10.4"
}

if [[ -n "$CLI_TAG" ]]; then
  KREUZBERG_TAG="$CLI_TAG"
elif [[ -n "${KREUZBERG_TAG:-}" ]]; then
  KREUZBERG_TAG="${KREUZBERG_TAG}"
else
  KREUZBERG_TAG="$(detect_kreuzberg_tag)"
fi

TARGET_VER="${KREUZBERG_TAG#v}"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

command -v cargo >/dev/null || die "cargo não encontrado (instale rustup)"
command -v cmake >/dev/null || die "cmake não encontrado (uv tool install cmake)"
command -v uv    >/dev/null || die "uv não encontrado"

echo "==> Clonando ${REPO_URL} @ ${KREUZBERG_TAG}"
rm -rf "$SRC_DIR"
git clone --depth 1 --branch "$KREUZBERG_TAG" "$REPO_URL" "$SRC_DIR"

echo "==> Habilitando ort-dynamic (load-dynamic) no kreuzberg-py"
# 1) Bindings Python: acrescenta a feature ort-dynamic à dependência kreuzberg.
sed -i 's|kreuzberg = { workspace = true, features = \["bundled-pdfium", "full"\] }|kreuzberg = { workspace = true, features = ["bundled-pdfium", "full", "ort-dynamic"] }|' \
  "$SRC_DIR/crates/kreuzberg-py/Cargo.toml"
grep -q 'ort-dynamic' "$SRC_DIR/crates/kreuzberg-py/Cargo.toml" \
  || die "patch do kreuzberg-py/Cargo.toml não aplicou"

# 2) tls-rustls no lugar de tls-native: evita exigir libssl-dev do sistema.
#    (ort-bundled continua declarado por outras features, mas load-dynamic prevalece.)
sed -i 's|ort-bundled = \["ort/download-binaries", "ort/tls-native"\]|ort-bundled = ["ort/download-binaries", "ort/tls-rustls"]|' \
  "$SRC_DIR/crates/kreuzberg/Cargo.toml"
grep -q 'ort/tls-rustls' "$SRC_DIR/crates/kreuzberg/Cargo.toml" \
  || die "patch do kreuzberg/Cargo.toml não aplicou"

echo "==> Compilando wheel (maturin, perfil release) — pode demorar bastante"
mkdir -p "$WHEEL_DIR"
( cd "$SRC_DIR/packages/python" && uvx maturin build --release --out "$WHEEL_DIR" )

WHEEL="$(ls -1 "$WHEEL_DIR"/kreuzberg-"${TARGET_VER}"-*.whl 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -z "$WHEEL" ]]; then
  WHEEL="$(ls -1 "$WHEEL_DIR"/kreuzberg-*.whl | sort -V | tail -n 1)"
fi
echo "==> Wheel gerado: $WHEEL"

if [[ "$DO_INSTALL" -eq 1 ]]; then
  echo "==> Instalando no .venv"
  uv pip install --python "${ROOT}/.venv/bin/python" --force-reinstall --no-deps "$WHEEL"
  echo "==> Instalado. O modo PaddleOCR GPU usa este wheel + ORT_DYLIB_PATH."
fi
