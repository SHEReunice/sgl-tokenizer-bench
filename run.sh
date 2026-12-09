#!/usr/bin/env bash
# ==============================================================================
# sgl-tokenizer-bench: One-Click CPU Tokenizer Throughput & Latency Benchmark
#
# Defaults:
#   - Mode     : throughput (concurrent saturation -> peak CPU req/s)
#   - Backend  : fast (fastokens; override with --backend hf or --backend both)
#   - Instance : W = 1 (single instance using full available cores)
#   - Lengths  : 4K / 32K / 64K / 128K / 256K / 1M tokens
#   - Corpus   : 3-domain 0%-overlap (LongBench-v2 + FineWeb-ZH + CodeParrot)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

# Defaults (can be overridden by env vars or CLI flags)
MODE="${MODE:-throughput}"
BACKEND="${BACKEND:-fast}"
PROFILE="${PROFILE:-capacity}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash}"
TOKENIZER="${TOKENIZER:-$REPO_ROOT/data/tokenizers/DeepSeek-V4.1-Flash/tokenizer.json}"
TOKENIZER_REPO="${TOKENIZER_REPO:-deepseek-ai/DeepSeek-V4.1-Flash}"
RAW_ROOT="${RAW_ROOT:-$REPO_ROOT/raw_corpora}"
CORPUS_DIR="${CORPUS_DIR:-$REPO_ROOT/data/corpus}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

CORES="${CORES:-}"
NO_SMT="${NO_SMT:-0}"
WORKERS="${WORKERS:-1}"
LENGTHS="${LENGTHS:-4096 32768 65536 131072 262144 1048576}"
CONC_MODE="${CONC_MODE:-mult}"
CONC_VALUES="${CONC_VALUES:-1 2 3 4 5 6}"
ROUNDS="${ROUNDS:-2}"
TARGET_DURATION_S="${TARGET_DURATION_S:-3.0}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-32}"
FASTOKENS_BPE_THREADS="${FASTOKENS_BPE_THREADS:-auto}"
USE_OFF_WORKER="${USE_OFF_WORKER:-0}"
NO_VERIFY_TOKENS="${NO_VERIFY_TOKENS:-0}"
NO_PLOT="${NO_PLOT:-0}"
RESUME="${RESUME:-0}"
QUICK="${QUICK:-0}"
REBUILD="${REBUILD:-0}"
BACKGROUND="${BACKGROUND:-0}"
ZH_SHARDS="${ZH_SHARDS:-40}"
CODE_SHARDS="${CODE_SHARDS:-1}"
MAX_SAMPLES_PER_DOMAIN="${MAX_SAMPLES_PER_DOMAIN:-0}"

usage() {
  cat << 'HELP'
Usage: ./run.sh [OPTIONS]

Core Options:
  --mode MODE             throughput (default) | single | all
  --backend BACKEND       fast (default, fastokens) | hf (HuggingFace) | both
  --profile PROFILE       capacity (default: full host cores) | scaling (multi-core ladder)
  --lengths "L1 L2 ..."   Prompt token lengths (default: "4096 32768 65536 131072 262144 1048576")
  --cores "K1 K2 ..."     Override auto-detected CPU core counts
  --no-smt                Skip SMT core count when auto-detecting cores
  --workers "W1 ..."      Independent process instances W (default: "1")
  --conc-mode MODE        mult (default) | fixed
  --conc-values "V1 ..."  Concurrency multipliers (default: "1 2 3 4 5 6") or fixed totals

Assets & Environment:
  --tokenizer PATH        Path to tokenizer.json (auto-downloads DeepSeek-V4.1-Flash if missing)
  --model-name NAME       Model display name in reports (default: DeepSeek-V4.1-Flash)
  --corpus-dir DIR        Directory of prepared <len>.jsonl corpora (default: ./data/corpus)
  --raw-root DIR          Directory of raw downloaded datasets (default: ./raw_corpora)
  --out DIR               Output directory for reports & charts (default: ./results)
  --hf-endpoint URL       HuggingFace endpoint (e.g. https://hf-mirror.com in CN)

Execution Controls:
  --quick                 Fast smoke run (4K & 32K, 1 round, shorter duration)
  --use-off-worker        Enable sgl-router off_worker::run path
  --bpe-threads POLICY    FASTOKENS_BPE_THREADS: auto (default) | match_cores | <int>
  --rounds N              Measured rounds per point (default: 2)
  --target-duration-s S   Min steady-state seconds per round (default: 3.0)
  --max-samples N         Max samples per length for --mode single (default: 32)
  --no-verify-tokens      Disable exact token-count check against corpus metadata
  --no-plot               Skip PNG generation (still produces CSV & Markdown)
  --resume                Skip already-completed points in summary.json
  --rebuild               Force rebuild of Rust harness binaries
  --background            Run detached with nohup (logs written to <out>/run.log)
  -h, --help              Show this help message

Examples:
  ./run.sh                                  # Full-core W=1 fastokens req/s across 4K..1M
  ./run.sh --backend both                   # Compare fastokens vs HF tokenizers
  ./run.sh --backend hf                     # Test HuggingFace tokenizers only
  ./run.sh --mode single --backend both     # Single-request latency comparison (Step 1)
  ./run.sh --mode all --backend both        # Full suite: single latency + peak req/s
  ./run.sh --quick --hf-endpoint https://hf-mirror.com
HELP
}

CUSTOM_LENGTHS=0
CUSTOM_CONC=0
CUSTOM_ROUNDS=0
CUSTOM_DUR=0
CUSTOM_MAX_SAMPLES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --lengths) LENGTHS="$2"; CUSTOM_LENGTHS=1; shift 2 ;;
    --cores) CORES="$2"; shift 2 ;;
    --no-smt) NO_SMT=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --conc-mode) CONC_MODE="$2"; shift 2 ;;
    --conc-values) CONC_VALUES="$2"; CUSTOM_CONC=1; shift 2 ;;
    --tokenizer) TOKENIZER="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --corpus-dir) CORPUS_DIR="$2"; shift 2 ;;
    --raw-root) RAW_ROOT="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --hf-endpoint) HF_ENDPOINT="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    --use-off-worker) USE_OFF_WORKER=1; shift ;;
    --bpe-threads) FASTOKENS_BPE_THREADS="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; CUSTOM_ROUNDS=1; shift 2 ;;
    --target-duration-s) TARGET_DURATION_S="$2"; CUSTOM_DUR=1; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; CUSTOM_MAX_SAMPLES=1; shift 2 ;;
    --no-verify-tokens) NO_VERIFY_TOKENS=1; shift ;;
    --no-plot) NO_PLOT=1; shift ;;
    --resume) RESUME=1; shift ;;
    --rebuild) REBUILD=1; shift ;;
    --background) BACKGROUND=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "$QUICK" == "1" ]]; then
  [[ "$CUSTOM_LENGTHS" == "0" ]] && LENGTHS="4096 32768"
  [[ "$CUSTOM_CONC" == "0" ]] && CONC_VALUES="1 2 4"
  [[ "$CUSTOM_ROUNDS" == "0" ]] && ROUNDS="1"
  [[ "$CUSTOM_DUR" == "0" ]] && TARGET_DURATION_S="1.5"
  [[ "$CUSTOM_MAX_SAMPLES" == "0" ]] && MAX_SAMPLES="8"
  ZH_SHARDS="4"
  [[ "$MAX_SAMPLES_PER_DOMAIN" == "0" ]] && MAX_SAMPLES_PER_DOMAIN="200"
fi

run_pipeline() {
  set -euo pipefail

  echo "========================================================================"
  echo " sgl-tokenizer-bench"
  echo "   mode=$MODE | backend=$BACKEND | workers=$WORKERS | lengths=($LENGTHS)"
  echo "   tokenizer=$TOKENIZER"
  echo "   corpus_dir=$CORPUS_DIR"
  echo "   out_dir=$OUT_DIR"
  echo "========================================================================"

  # 1. Check basic tools & select Python interpreter
  for tool in python3 curl; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "ERROR: required command '$tool' not found." >&2
      exit 1
    fi
  done
  local PYTHON_BIN="${PYTHON_BIN:-python3}"
  if [[ "$PYTHON_BIN" == "python3" && -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  fi
  if [[ -d "$REPO_ROOT/.pydeps" ]]; then
    export PYTHONPATH="$REPO_ROOT/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
  fi

  # 2. Build Rust harness if needed
  local BENCH_BIN="$REPO_ROOT/harness/target/release/sgl-router-tok-bench"
  local PREP_BIN="$REPO_ROOT/harness/target/release/sgl-router-corpus-prep"
  if [[ "$REBUILD" == "1" || ! -x "$BENCH_BIN" || ! -x "$PREP_BIN" ]]; then
    echo ""
    echo ">>> [Step 1/4] Building Rust benchmark harness ..."
    "$REPO_ROOT/harness/build.sh"
  else
    echo ">>> [Step 1/4] Using existing Rust binaries under harness/target/release/"
  fi

  # 3. Ensure tokenizer.json exists
  if [[ ! -s "$TOKENIZER" ]]; then
    echo ""
    echo ">>> [Step 2/4] Downloading tokenizer.json ($TOKENIZER_REPO) ..."
    "$REPO_ROOT/data_prep/download_raw_corpora.sh" \
      --hf-endpoint "$HF_ENDPOINT" \
      --tokenizer-repo "$TOKENIZER_REPO" \
      --tokenizer-out "$TOKENIZER" \
      --tokenizer-only
  else
    echo ">>> [Step 2/4] Using tokenizer: $TOKENIZER"
  fi

  # 4. Ensure all required <length>.jsonl corpus files exist
  local MISSING_LENGTHS=()
  for len in $LENGTHS; do
    if [[ ! -s "$CORPUS_DIR/${len}.jsonl" ]]; then
      MISSING_LENGTHS+=("$len")
    fi
  done

  if [[ ${#MISSING_LENGTHS[@]} -gt 0 ]]; then
    # Verify pyarrow BEFORE downloading raw datasets; auto-bootstrap local .venv if missing
    if ! "$PYTHON_BIN" -c "import pyarrow" >/dev/null 2>&1; then
      if [[ "${AUTO_VENV:-1}" == "1" ]]; then
        echo ""
        echo ">>> [Deps] pyarrow not found in $PYTHON_BIN; installing isolated copy under $REPO_ROOT ..."
        if python3 -m venv --system-site-packages "$REPO_ROOT/.venv" >/dev/null 2>&1; then
          PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
          "$PYTHON_BIN" -m pip install --quiet pyarrow
          echo ">>> [Deps] Installed pyarrow into $REPO_ROOT/.venv"
        else
          rm -rf "$REPO_ROOT/.venv"
          mkdir -p "$REPO_ROOT/.pydeps"
          if command -v pip3 >/dev/null 2>&1; then
            pip3 install --quiet --target "$REPO_ROOT/.pydeps" pyarrow
          else
            "$PYTHON_BIN" -m pip install --quiet --target "$REPO_ROOT/.pydeps" pyarrow
          fi
          export PYTHONPATH="$REPO_ROOT/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
          echo ">>> [Deps] Installed pyarrow into $REPO_ROOT/.pydeps"
        fi
      else
        echo "ERROR: pyarrow is required to build corpora. Install with: pip install -r requirements.txt" >&2
        exit 1
      fi
    fi

    echo ""
    echo ">>> [Step 3/4] Preparing missing 0%-overlap corpora for lengths: ${MISSING_LENGTHS[*]} ..."
    "$REPO_ROOT/data_prep/download_raw_corpora.sh" \
      --hf-endpoint "$HF_ENDPOINT" \
      --out-root "$RAW_ROOT" \
      --zh-shards "$ZH_SHARDS" \
      --code-shards "$CODE_SHARDS" \
      --corpora-only

    local PREP_ARGS=(
      --prep-bin "$PREP_BIN"
      --tokenizer "$TOKENIZER"
      --raw-root "$RAW_ROOT"
      --out-dir "$CORPUS_DIR"
      --lengths "${MISSING_LENGTHS[@]}"
      --skip-existing
    )
    if [[ "$MAX_SAMPLES_PER_DOMAIN" != "0" ]]; then
      PREP_ARGS+=(--max-samples-per-domain "$MAX_SAMPLES_PER_DOMAIN")
    fi
    "$PYTHON_BIN" -u "$REPO_ROOT/data_prep/prepare_disjoint_corpus.py" "${PREP_ARGS[@]}"
  else
    echo ">>> [Step 3/4] All required corpora already present under $CORPUS_DIR"
  fi

  # 5. Run benchmark
  echo ""
  echo ">>> [Step 4/4] Running benchmark ..."
  local CMD=(
    "$PYTHON_BIN" -u "$REPO_ROOT/bench/run_bench.py"
    --mode "$MODE"
    --backend "$BACKEND"
    --profile "$PROFILE"
    --model-name "$MODEL_NAME"
    --tokenizer "$TOKENIZER"
    --corpus-dir "$CORPUS_DIR"
    --bin "$BENCH_BIN"
    --workers $WORKERS
    --lengths $LENGTHS
    --conc-mode "$CONC_MODE"
    --conc-values $CONC_VALUES
    --rounds "$ROUNDS"
    --target-duration-s "$TARGET_DURATION_S"
    --warmup-runs "$WARMUP_RUNS"
    --max-samples "$MAX_SAMPLES"
    --fastokens-bpe-threads "$FASTOKENS_BPE_THREADS"
    --out "$OUT_DIR"
  )
  [[ -n "$CORES" ]] && CMD+=(--cores $CORES)
  [[ "$NO_SMT" == "1" ]] && CMD+=(--no-smt)
  [[ "$USE_OFF_WORKER" == "1" ]] && CMD+=(--use-off-worker)
  [[ "$NO_VERIFY_TOKENS" == "1" ]] && CMD+=(--no-verify-tokens)
  [[ "$NO_PLOT" == "1" ]] && CMD+=(--no-plot)
  [[ "$RESUME" == "1" ]] && CMD+=(--resume)
  [[ "$QUICK" == "1" ]] && CMD+=(--quick)

  "${CMD[@]}"

  echo ""
  echo "=== BENCHMARK FINISHED ==="
  echo "  Results saved to: $OUT_DIR"
}

mkdir -p "$OUT_DIR"
if [[ "$BACKGROUND" == "1" ]]; then
  LOG_FILE="$OUT_DIR/run.log"
  PID_FILE="$OUT_DIR/run.pid"
  export REPO_ROOT MODE BACKEND PROFILE MODEL_NAME TOKENIZER TOKENIZER_REPO RAW_ROOT CORPUS_DIR OUT_DIR HF_ENDPOINT
  export CORES NO_SMT WORKERS LENGTHS CONC_MODE CONC_VALUES ROUNDS TARGET_DURATION_S WARMUP_RUNS MAX_SAMPLES
  export FASTOKENS_BPE_THREADS USE_OFF_WORKER NO_VERIFY_TOKENS NO_PLOT RESUME QUICK REBUILD ZH_SHARDS CODE_SHARDS MAX_SAMPLES_PER_DOMAIN
  export -f run_pipeline
  nohup bash -c 'run_pipeline' > "$LOG_FILE" 2>&1 < /dev/null &
  PID=$!
  echo "$PID" > "$PID_FILE"
  echo "Benchmark started in background (PID=$PID)"
  echo "  Log  : $LOG_FILE"
  echo "  Watch: tail -f $LOG_FILE"
else
  run_pipeline
fi
