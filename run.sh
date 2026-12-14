#!/usr/bin/env bash
# run.sh — Plug-and-play launcher for inklingd (prompt inference, benchmarks, and hot-map calibration).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$REPO_ROOT/build/inkd_bench"
ENV_FILE="$REPO_ROOT/.inkd.env"

# Preserve explicit caller environment overrides so precedence is: CLI > env > .inkd.env > defaults
_ENV_MODEL_DIR="${INKD_MODEL_DIR:-}"
_ENV_PINNED_RAM_GIB="${INKD_PINNED_RAM_GIB:-}"
_ENV_VRAM_EXPERT_GIB="${INKD_VRAM_EXPERT_GIB:-}"
_ENV_THREADS="${INKD_THREADS:-}"
_ENV_HOT_MAP="${INKD_HOT_MAP:-}"
_ENV_PYTHON="${INKD_PYTHON:-}"

if [[ -f "$ENV_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$ENV_FILE"
fi

[[ -n "$_ENV_MODEL_DIR" ]] && INKD_MODEL_DIR="$_ENV_MODEL_DIR"
[[ -n "$_ENV_PINNED_RAM_GIB" ]] && INKD_PINNED_RAM_GIB="$_ENV_PINNED_RAM_GIB"
[[ -n "$_ENV_VRAM_EXPERT_GIB" ]] && INKD_VRAM_EXPERT_GIB="$_ENV_VRAM_EXPERT_GIB"
[[ -n "$_ENV_THREADS" ]] && INKD_THREADS="$_ENV_THREADS"
[[ -n "$_ENV_HOT_MAP" ]] && INKD_HOT_MAP="$_ENV_HOT_MAP"
[[ -n "$_ENV_PYTHON" ]] && INKD_PYTHON="$_ENV_PYTHON"

MODEL_DIR="${INKD_MODEL_DIR:-$REPO_ROOT/models/Inkling-2-Small-EXL3-2.55bpw}"
PINNED_RAM_GIB="${INKD_PINNED_RAM_GIB:-}"
VRAM_EXPERT_GIB="${INKD_VRAM_EXPERT_GIB:-}"
LOAD_THREADS="${INKD_THREADS:-}"
HOT_MAP="${INKD_HOT_MAP:-}"
PYTHON_BIN="${INKD_PYTHON:-python3}"

MODE=""
PROMPT_TEXT=""
RAW_PROMPT=0
CAL_OUT="$REPO_ROOT/hot_map.txt"

MAX_CONTEXT=""
CHUNK=""
GEN_TOKENS=""
DENSE_FMT="mxfp8"
ENABLE_MTP="1"
MTP_FMT="nvfp4"
MTP_DEPTH="7"
DSA_WEIGHTS=""
DSA_TOPK=""
KV_FP8=""
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./run.sh <mode> [options] [-- <raw inkd_bench flags>]

Modes (pick one):
  --prompt "<TEXT>"        Encode prompt via scripts/inkd_tok.py, generate with MXFP8
                           dense + NVFP4 Block-8 MTP defaults, and decode back to text
  --bench                  Run RAW vs MTP bit-exact parity check + decode/prefill benchmark
  --calibrate [OUT_FILE]   Run diverse 2K-token calibration and save expert hot map
                           (default OUT_FILE: ./hot_map.txt)

Options:
  --model <PATH>           Path to Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw checkpoint
                           (overrides $INKD_MODEL_DIR and .inkd.env)
  --raw                    Skip chat template formatting in --prompt mode
  --max-context <N>        Maximum KV context length (default: 16384)
  --chunk <N>              Prefill chunk size (default: 2048 for --prompt/--calibrate,
                           8192 for --bench)
  --gen-tokens <N>         Number of tokens to generate (default: 256 for --prompt,
                           128 for --bench, 32 for --calibrate)
  --dense-fmt <FMT>        Dense format: mxfp8 | bf16 | fp8 | nvfp4 | nf12 (default: mxfp8)
  --mtp <0|1>              Enable lossless MTP speculative decoding (default: 1)
  --mtp-fmt <FMT>          MTP linear format: nvfp4 | mxfp8 | bf16 | fp8 | nf12 (default: nvfp4)
  --mtp-depth <D>          MTP draft depth (default: 7 -> Block-8 verification)
  --hot-map <FILE>         Expert hot-map file (auto-uses ./hot_map.txt if present)
  --pinned-ram-gib <G>     Pinned host RAM budget in GiB (default: from .inkd.env)
  --vram-expert-gib <G>    VRAM expert cache cap in GiB (default: from .inkd.env / 82)
  --threads <N>            Host loader threads (default: from .inkd.env)
  --dsa-weights <FILE>     Gate-2 8-layer Lightning Indexer weights for 64K-256K+ context
  --dsa-topk <K>           Gate-2 far keys per KV head (default: 2048)
  --kv-fp8 <0|1>           Enable FP8 E4M3 global KV cache (default: 0)
  -- <ARGS...>             Pass any additional flags directly to build/inkd_bench
  -h, --help               Show this help message and exit

Examples:
  ./run.sh --prompt "Explain Blackwell MXFP8 tensor cores in 3 bullets."
  ./run.sh --model /data/Inkling-2-Small-EXL3-2.55bpw --prompt "Hello!" --gen-tokens 128
  ./run.sh --bench -- --profile
  ./run.sh --calibrate ./hot_map.txt
EOF
}

if [[ $# -eq 0 ]]; then
    usage
    exit 0
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prompt)
            [[ $# -ge 2 ]] || { echo "Error: --prompt requires text." >&2; exit 1; }
            MODE="prompt"
            PROMPT_TEXT="$2"
            shift 2
            ;;
        --bench)
            MODE="bench"
            shift 1
            ;;
        --calibrate)
            MODE="calibrate"
            if [[ $# -ge 2 && "$2" != -* ]]; then
                CAL_OUT="$2"
                shift 2
            else
                shift 1
            fi
            ;;
        --model)
            [[ $# -ge 2 ]] || { echo "Error: --model requires a path." >&2; exit 1; }
            MODEL_DIR="$2"
            shift 2
            ;;
        --raw)
            RAW_PROMPT=1
            shift 1
            ;;
        --max-context)
            [[ $# -ge 2 ]] || { echo "Error: --max-context requires a value." >&2; exit 1; }
            MAX_CONTEXT="$2"
            shift 2
            ;;
        --chunk)
            [[ $# -ge 2 ]] || { echo "Error: --chunk requires a value." >&2; exit 1; }
            CHUNK="$2"
            shift 2
            ;;
        --gen-tokens)
            [[ $# -ge 2 ]] || { echo "Error: --gen-tokens requires a value." >&2; exit 1; }
            GEN_TOKENS="$2"
            shift 2
            ;;
        --dense-fmt)
            [[ $# -ge 2 ]] || { echo "Error: --dense-fmt requires a value." >&2; exit 1; }
            DENSE_FMT="$2"
            shift 2
            ;;
        --mtp)
            [[ $# -ge 2 ]] || { echo "Error: --mtp requires 0 or 1." >&2; exit 1; }
            ENABLE_MTP="$2"
            shift 2
            ;;
        --mtp-fmt)
            [[ $# -ge 2 ]] || { echo "Error: --mtp-fmt requires a value." >&2; exit 1; }
            MTP_FMT="$2"
            shift 2
            ;;
        --mtp-depth)
            [[ $# -ge 2 ]] || { echo "Error: --mtp-depth requires a value." >&2; exit 1; }
            MTP_DEPTH="$2"
            shift 2
            ;;
        --hot-map)
            [[ $# -ge 2 ]] || { echo "Error: --hot-map requires a file path." >&2; exit 1; }
            HOT_MAP="$2"
            shift 2
            ;;
        --pinned-ram-gib)
            [[ $# -ge 2 ]] || { echo "Error: --pinned-ram-gib requires a value." >&2; exit 1; }
            PINNED_RAM_GIB="$2"
            shift 2
            ;;
        --vram-expert-gib)
            [[ $# -ge 2 ]] || { echo "Error: --vram-expert-gib requires a value." >&2; exit 1; }
            VRAM_EXPERT_GIB="$2"
            shift 2
            ;;
        --threads)
            [[ $# -ge 2 ]] || { echo "Error: --threads requires a value." >&2; exit 1; }
            LOAD_THREADS="$2"
            shift 2
            ;;
        --dsa-weights)
            [[ $# -ge 2 ]] || { echo "Error: --dsa-weights requires a file path." >&2; exit 1; }
            DSA_WEIGHTS="$2"
            shift 2
            ;;
        --dsa-topk)
            [[ $# -ge 2 ]] || { echo "Error: --dsa-topk requires a value." >&2; exit 1; }
            DSA_TOPK="$2"
            shift 2
            ;;
        --kv-fp8)
            [[ $# -ge 2 ]] || { echo "Error: --kv-fp8 requires 0 or 1." >&2; exit 1; }
            KV_FP8="$2"
            shift 2
            ;;
        --)
            shift 1
            EXTRA_ARGS+=("$@")
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option '$1' (pass raw engine flags after '--')" >&2
            echo "Run './run.sh --help' for usage." >&2
            exit 1
            ;;
    esac
done

if [[ -z "$MODE" ]]; then
    echo "Error: specify one of --prompt, --bench, or --calibrate." >&2
    echo "Run './run.sh --help' for usage." >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "Error: $BIN is not built yet." >&2
    echo "Run:  ./setup.sh --model-dir /path/to/Inkling-2-Small-EXL3-2.55bpw" >&2
    exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "Error: model directory not found: $MODEL_DIR" >&2
    echo "Pass --model /path/to/Inkling-2-Small-EXL3-2.55bpw, set INKD_MODEL_DIR, or run ./setup.sh." >&2
    exit 1
fi

# Auto-pick calibrated ./hot_map.txt in prompt/bench modes if present and not overridden
if [[ "$MODE" != "calibrate" && -z "$HOT_MAP" && -f "$REPO_ROOT/hot_map.txt" ]]; then
    HOT_MAP="$REPO_ROOT/hot_map.txt"
    echo "[run.sh] Using calibrated hot map: $HOT_MAP" >&2
fi

require_py_tok() {
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        echo "Error: $PYTHON_BIN not found. Install Python 3 + 'pip install tokenizers jinja2'." >&2
        exit 1
    fi
    if ! "$PYTHON_BIN" -c "import tokenizers" >/dev/null 2>&1 && \
       ! "$PYTHON_BIN" -c "import transformers" >/dev/null 2>&1; then
        echo "Error: Python package 'tokenizers' is required for text tokenization." >&2
        echo "Install with:  pip install tokenizers jinja2" >&2
        exit 1
    fi
}

COMMON_ARGS=(
    --model "$MODEL_DIR"
    --dense-fmt "$DENSE_FMT"
    --mtp "$ENABLE_MTP"
    --mtp-fmt "$MTP_FMT"
    --mtp-depth "$MTP_DEPTH"
)
[[ -n "$MAX_CONTEXT" ]] && COMMON_ARGS+=(--max-context "$MAX_CONTEXT")
[[ -n "$PINNED_RAM_GIB" ]] && COMMON_ARGS+=(--pinned-ram-gib "$PINNED_RAM_GIB")
[[ -n "$VRAM_EXPERT_GIB" ]] && COMMON_ARGS+=(--vram-expert-gib "$VRAM_EXPERT_GIB")
[[ -n "$LOAD_THREADS" ]] && COMMON_ARGS+=(--threads "$LOAD_THREADS")
[[ -n "$HOT_MAP" ]] && COMMON_ARGS+=(--hot-map "$HOT_MAP")
[[ -n "$DSA_WEIGHTS" ]] && COMMON_ARGS+=(--dsa-weights "$DSA_WEIGHTS")
[[ -n "$DSA_TOPK" ]] && COMMON_ARGS+=(--dsa-topk "$DSA_TOPK")
[[ -n "$KV_FP8" ]] && COMMON_ARGS+=(--kv-fp8 "$KV_FP8")

TMP_FILES=()
cleanup() {
    for f in "${TMP_FILES[@]}"; do
        [[ -n "$f" && -f "$f" ]] && rm -f "$f"
    done
}
trap cleanup EXIT

case "$MODE" in
    prompt)
        require_py_tok
        TMP_PROMPT="$(mktemp "${TMPDIR:-/tmp}/inkd_prompt.XXXXXX")"
        TMP_OUT="$(mktemp "${TMPDIR:-/tmp}/inkd_out.XXXXXX")"
        TMP_FILES+=("$TMP_PROMPT" "$TMP_OUT")

        TOK_ARGS=(--model "$MODEL_DIR" --encode "$PROMPT_TEXT")
        [[ "$RAW_PROMPT" -eq 1 ]] && TOK_ARGS+=(--raw)
        "$PYTHON_BIN" "$REPO_ROOT/scripts/inkd_tok.py" "${TOK_ARGS[@]}" > "$TMP_PROMPT"

        USE_CHUNK="${CHUNK:-2048}"
        USE_GEN="${GEN_TOKENS:-256}"

        "$BIN" \
            "${COMMON_ARGS[@]}" \
            --chunk "$USE_CHUNK" \
            --prompt-file "$TMP_PROMPT" \
            --gen-tokens "$USE_GEN" \
            "${EXTRA_ARGS[@]}" > "$TMP_OUT"

        GEN_LINE="$(grep '^GENERATED_IDS:' "$TMP_OUT" | tail -n 1 || true)"
        if [[ -z "$GEN_LINE" ]]; then
            echo "Error: engine did not emit GENERATED_IDS." >&2
            exit 1
        fi
        echo ""
        echo "=== Output ==="
        "$PYTHON_BIN" "$REPO_ROOT/scripts/inkd_tok.py" --model "$MODEL_DIR" --decode "$GEN_LINE"
        ;;

    bench)
        USE_CHUNK="${CHUNK:-8192}"
        USE_GEN="${GEN_TOKENS:-128}"
        BENCH_PROMPT_ARGS=()
        if command -v "$PYTHON_BIN" >/dev/null 2>&1 && \
           ("$PYTHON_BIN" -c "import tokenizers" >/dev/null 2>&1 || "$PYTHON_BIN" -c "import transformers" >/dev/null 2>&1); then
            TMP_PROMPT="$(mktemp "${TMPDIR:-/tmp}/inkd_bench_prompt.XXXXXX")"
            TMP_FILES+=("$TMP_PROMPT")
            "$PYTHON_BIN" "$REPO_ROOT/scripts/inkd_tok.py" \
                --model "$MODEL_DIR" \
                --encode "Write a lock-free MPSC ring buffer in C++20 with acquire-release memory ordering and explain its correctness." \
                > "$TMP_PROMPT"
            BENCH_PROMPT_ARGS=(--prompt-file "$TMP_PROMPT")
        else
            echo "[run.sh] Python 'tokenizers' not installed; using fallback token IDs for --bench." >&2
        fi

        exec "$BIN" \
            "${COMMON_ARGS[@]}" \
            --chunk "$USE_CHUNK" \
            --gen-tokens "$USE_GEN" \
            --parity-check \
            --bench-prefill-suite \
            "${BENCH_PROMPT_ARGS[@]}" \
            "${EXTRA_ARGS[@]}"
        ;;

    calibrate)
        require_py_tok
        TMP_CAL="$(mktemp "${TMPDIR:-/tmp}/inkd_cal.XXXXXX")"
        TMP_FILES+=("$TMP_CAL")

        "$PYTHON_BIN" "$REPO_ROOT/scripts/inkd_cal.py" --model "$MODEL_DIR" --target-len 2048 > "$TMP_CAL"

        USE_CHUNK="${CHUNK:-2048}"
        USE_GEN="${GEN_TOKENS:-32}"

        "$BIN" \
            "${COMMON_ARGS[@]}" \
            --chunk "$USE_CHUNK" \
            --prompt-file "$TMP_CAL" \
            --gen-tokens "$USE_GEN" \
            --dump-hot-map "$CAL_OUT" \
            "${EXTRA_ARGS[@]}" > /dev/null

        echo "[run.sh] Saved calibrated expert hot map -> $CAL_OUT" >&2
        echo "[run.sh] Future ./run.sh calls will automatically load ./hot_map.txt (or pass --hot-map $CAL_OUT)." >&2
        ;;
esac
