#!/usr/bin/env bash
# setup.sh — Plug-and-play environment check, model validator, and Blackwell build script for inklingd.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_REPO="Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw"
ENV_FILE="$REPO_ROOT/.inkd.env"

MODEL_DIR="${INKD_MODEL_DIR:-}"
DOWNLOAD_DIR=""
DO_DOWNLOAD=0
CUDA_ARCH="${CUDA_ARCH:-sm_120a}"
SKIP_BUILD=0

usage() {
    cat <<'EOF'
Usage: ./setup.sh [options]

Configure and build inklingd for an existing or freshly downloaded
Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw checkpoint.

Options:
  --model-dir <PATH>     Point directly at an already-downloaded checkpoint
                         (zero re-download; also reads $INKD_MODEL_DIR)
  --download [DEST_DIR]  Download Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw via
                         huggingface-cli / huggingface_hub
                         (default DEST_DIR: ./models/Inkling-2-Small-EXL3-2.55bpw)
  --arch <SM_ARCH>       Target CUDA architecture (default: sm_120a for Blackwell)
  --skip-build           Validate checkpoint and write .inkd.env without compiling
  -h, --help             Show this help message and exit

Examples:
  # 1) Already have the EXL3 quant on disk (zero download):
  ./setup.sh --model-dir /path/to/Inkling-2-Small-EXL3-2.55bpw

  # 2) Download the quant fresh and build:
  ./setup.sh --download ./models/Inkling-2-Small-EXL3-2.55bpw
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir)
            [[ $# -ge 2 ]] || { echo "Error: --model-dir requires a path." >&2; exit 1; }
            MODEL_DIR="$2"
            shift 2
            ;;
        --download)
            DO_DOWNLOAD=1
            if [[ $# -ge 2 && "$2" != -* ]]; then
                DOWNLOAD_DIR="$2"
                shift 2
            else
                DOWNLOAD_DIR="$REPO_ROOT/models/Inkling-2-Small-EXL3-2.55bpw"
                shift 1
            fi
            ;;
        --arch)
            [[ $# -ge 2 ]] || { echo "Error: --arch requires a CUDA arch (e.g. sm_120a)." >&2; exit 1; }
            CUDA_ARCH="$2"
            shift 2
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift 1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1'" >&2
            echo "Run './setup.sh --help' for usage." >&2
            exit 1
            ;;
    esac
done

echo "=== inklingd setup ==="

# 1. Resolve model directory (and optionally download ONLY if --download was explicitly passed)
if [[ "$DO_DOWNLOAD" -eq 1 ]]; then
    MODEL_DIR="$DOWNLOAD_DIR"
    mkdir -p "$MODEL_DIR"
    echo "[1/5] Downloading $HF_REPO -> $MODEL_DIR ..."
    if command -v hf >/dev/null 2>&1; then
        hf download "$HF_REPO" --local-dir "$MODEL_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$HF_REPO" --local-dir "$MODEL_DIR"
    elif command -v python3 >/dev/null 2>&1 && python3 -c "import huggingface_hub" >/dev/null 2>&1; then
        python3 - "$HF_REPO" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
    else
        echo "Error: --download requires huggingface_hub (hf / huggingface-cli)." >&2
        echo "Install it with:  pip install -U huggingface_hub" >&2
        exit 1
    fi
else
    if [[ -z "$MODEL_DIR" ]]; then
        if [[ -d "$REPO_ROOT/models/Inkling-2-Small-EXL3-2.55bpw" ]]; then
            MODEL_DIR="$REPO_ROOT/models/Inkling-2-Small-EXL3-2.55bpw"
        else
            echo "Error: no model directory specified." >&2
            echo "" >&2
            echo "If you already downloaded $HF_REPO, point directly at it (zero download):" >&2
            echo "  ./setup.sh --model-dir /path/to/Inkling-2-Small-EXL3-2.55bpw" >&2
            echo "" >&2
            echo "Or download it fresh with:" >&2
            echo "  ./setup.sh --download ./models/Inkling-2-Small-EXL3-2.55bpw" >&2
            exit 1
        fi
    fi
fi

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "Error: model directory does not exist: $MODEL_DIR" >&2
    exit 1
fi
MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
if [[ "$DO_DOWNLOAD" -eq 0 ]]; then
    echo "[1/5] Using existing checkpoint directory (zero download): $MODEL_DIR"
fi

# 2. Validate checkpoint completeness (without modifying or downloading anything)
echo "[2/5] Validating checkpoint at: $MODEL_DIR"
missing=()
check_file() {
    local rel="$1"
    if [[ ! -f "$MODEL_DIR/$rel" ]]; then
        missing+=("$rel")
    fi
}

check_file "tokenizer.json"
check_file "mtp.safetensors"
for i in $(seq -w 1 24); do
    check_file "model-dense-000${i}-of-00024.safetensors"
done
for i in $(seq -w 0 47); do
    check_file "model-experts-${i}.safetensors"
done

if [[ "${#missing[@]}" -gt 0 ]]; then
    echo "Error: checkpoint validation failed (${#missing[@]} of 74 required files missing)." >&2
    show_n="${#missing[@]}"
    if (( show_n > 10 )); then show_n=10; fi
    for ((idx=0; idx<show_n; idx++)); do
        echo "  missing: ${missing[$idx]}" >&2
    done
    if (( ${#missing[@]} > 10 )); then
        echo "  ... and $(( ${#missing[@]} - 10 )) more." >&2
    fi
    echo "Expected a complete $HF_REPO directory." >&2
    exit 1
fi
echo "      OK: verified all 74/74 checkpoint files (tokenizer.json, mtp.safetensors, 24 dense shards, 48 expert shards)."

# 3. Check CUDA / nvcc and Python dependencies
echo "[3/5] Checking CUDA toolkit and Python dependencies..."
NVCC_BIN="${NVCC:-}"
if [[ -z "$NVCC_BIN" ]]; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        NVCC_BIN="/usr/local/cuda/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        NVCC_BIN="$(command -v nvcc)"
    fi
fi

if [[ -n "$NVCC_BIN" && -x "$NVCC_BIN" ]]; then
    NVCC_VER="$("$NVCC_BIN" --version | awk '/release/ {for (i=1;i<=NF;i++) if ($i=="release") print $(i+1)}' | tr -d ',')"
    echo "      CUDA nvcc: $NVCC_BIN (release ${NVCC_VER:-unknown}, target arch=$CUDA_ARCH)"
else
    if [[ "$SKIP_BUILD" -eq 0 ]]; then
        echo "Error: nvcc not found (checked \$NVCC, /usr/local/cuda/bin/nvcc, and \$PATH)." >&2
        echo "Install the CUDA Toolkit (12.8+ / 13.x for sm_120a) or set NVCC=/path/to/nvcc." >&2
        exit 1
    else
        echo "      Warning: nvcc not found (continuing because --skip-build was set)."
    fi
fi

PYTHON_BIN="${INKD_PYTHON:-python3}"
if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    MISSING_PY=()
    "$PYTHON_BIN" -c "import tokenizers" >/dev/null 2>&1 || MISSING_PY+=("tokenizers")
    "$PYTHON_BIN" -c "import jinja2" >/dev/null 2>&1 || MISSING_PY+=("jinja2")
    if [[ "${#MISSING_PY[@]}" -eq 0 ]]; then
        echo "      Python 3:  OK ($PYTHON_BIN has tokenizers + jinja2)"
    else
        echo "      Python 3:  missing ${MISSING_PY[*]} (needed for --prompt / --calibrate text tokenization)"
        echo "                 Install with:  pip install tokenizers jinja2"
    fi
else
    echo "      Python 3:  not found (install python3 + 'pip install tokenizers jinja2' for --prompt / --calibrate)"
fi

# 4. Build build/inkd_bench
NCPUS="$(nproc 2>/dev/null || echo 8)"
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo "[4/5] Building build/inkd_bench (CUDA_ARCH=$CUDA_ARCH, -j$NCPUS)..."
    make -C "$REPO_ROOT" -j"$NCPUS" NVCC="$NVCC_BIN" CUDA_ARCH="$CUDA_ARCH" all
    echo "      OK: built $REPO_ROOT/build/inkd_bench"
else
    echo "[4/5] Skipping build (--skip-build)."
fi

# 5. Auto-detect host RAM & CPU threads and write .inkd.env (gitignored)
echo "[5/5] Detecting host memory & saving .inkd.env..."
RAM_GIB=0
if command -v free >/dev/null 2>&1; then
    RAM_GIB="$(free -g | awk '/^Mem:/ {print $2}')"
fi
if [[ -z "$RAM_GIB" || "$RAM_GIB" -le 0 ]] && [[ -r /proc/meminfo ]]; then
    RAM_GIB="$(awk '/^MemTotal:/ {printf "%d\n", $2 / 1048576}' /proc/meminfo)"
fi
RAM_GIB="${RAM_GIB:-128}"

if (( RAM_GIB >= 176 )); then
    PINNED_RAM_GIB=140
else
    PINNED_RAM_GIB=$(( RAM_GIB - 45 ))
    if (( PINNED_RAM_GIB < 16 )); then
        PINNED_RAM_GIB=16
    fi
fi

if (( NCPUS >= 20 )); then
    LOAD_THREADS=10
elif (( NCPUS >= 8 )); then
    LOAD_THREADS=$(( NCPUS / 2 ))
else
    LOAD_THREADS=$(( NCPUS > 2 ? NCPUS : 2 ))
fi

VRAM_EXPERT_GIB=82

{
    echo "# Generated by setup.sh — sourced automatically by ./run.sh (gitignored)"
    printf 'INKD_MODEL_DIR=%q\n' "$MODEL_DIR"
    printf 'INKD_CUDA_ARCH=%q\n' "$CUDA_ARCH"
    printf 'INKD_PINNED_RAM_GIB=%q\n' "$PINNED_RAM_GIB"
    printf 'INKD_VRAM_EXPERT_GIB=%q\n' "$VRAM_EXPERT_GIB"
    printf 'INKD_THREADS=%q\n' "$LOAD_THREADS"
} > "$ENV_FILE"

echo "      Host RAM:       ${RAM_GIB} GiB -> INKD_PINNED_RAM_GIB=${PINNED_RAM_GIB} (leaves $((RAM_GIB - PINNED_RAM_GIB)) GiB headroom)"
echo "      Loader threads: ${LOAD_THREADS} (from ${NCPUS} logical CPUs)"
echo "      Saved config:   $ENV_FILE"
echo ""
echo "Ready! Copy-paste any of these commands to run:"
echo "  ./run.sh --prompt \"Write a lock-free ring buffer in C++20 and explain its memory ordering.\""
echo "  ./run.sh --bench"
echo "  ./run.sh --calibrate"
