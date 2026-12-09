#!/usr/bin/env bash
set -euo pipefail

# Open-source reproducible asset downloader for sgl-tokenizer-bench:
#   1. Default tokenizer (deepseek-ai/DeepSeek-V4.1-Flash tokenizer.json)
#   2. 3-domain raw corpora:
#      - zai-org/LongBench-v2 (English & long-context)
#      - opencsg/Fineweb-Edu-Chinese-V2.1 (Chinese)
#      - codeparrot/codeparrot-clean (Python code)
#
# Override HF_ENDPOINT=https://hf-mirror.com if running in mainland China.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/raw_corpora}"
TOKENIZER_OUT="${TOKENIZER_OUT:-$REPO_ROOT/data/tokenizers/DeepSeek-V4.1-Flash/tokenizer.json}"
TOKENIZER_REPO="${TOKENIZER_REPO:-deepseek-ai/DeepSeek-V4.1-Flash}"
ZH_SHARDS="${ZH_SHARDS:-40}"
CODE_SHARDS="${CODE_SHARDS:-1}"
JOBS="${JOBS:-6}"
DOWNLOAD_TOKENIZER="${DOWNLOAD_TOKENIZER:-1}"
DOWNLOAD_CORPORA="${DOWNLOAD_CORPORA:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-endpoint) HF_ENDPOINT="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --tokenizer-out) TOKENIZER_OUT="$2"; shift 2 ;;
    --tokenizer-repo) TOKENIZER_REPO="$2"; shift 2 ;;
    --zh-shards) ZH_SHARDS="$2"; shift 2 ;;
    --code-shards) CODE_SHARDS="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --tokenizer-only) DOWNLOAD_TOKENIZER=1; DOWNLOAD_CORPORA=0; shift ;;
    --corpora-only) DOWNLOAD_TOKENIZER=0; DOWNLOAD_CORPORA=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--hf-endpoint URL] [--out-root DIR] [--tokenizer-out FILE] [--zh-shards N] [--code-shards N] [--tokenizer-only|--corpora-only]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

export HF_ENDPOINT OUT_ROOT

download_one() {
  set -euo pipefail
  local url="$1"
  local dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -s "$dest" ]]; then
    echo "[SKIP] $dest ($(stat -c%s "$dest" 2>/dev/null || wc -c < "$dest") bytes)"
    return 0
  fi
  local tmp="${dest}.part"
  echo "[GET ] $url -> $dest"
  curl -fL --retry 5 --retry-delay 2 --connect-timeout 15 --max-time 900 -sS "$url" -o "$tmp"
  mv "$tmp" "$dest"
  echo "[DONE] $dest ($(stat -c%s "$dest" 2>/dev/null || wc -c < "$dest") bytes)"
}
export -f download_one

if [[ "$DOWNLOAD_TOKENIZER" == "1" ]]; then
  echo "=== [Assets] Downloading tokenizer.json ($TOKENIZER_REPO) ==="
  download_one "${HF_ENDPOINT}/${TOKENIZER_REPO}/resolve/main/tokenizer.json" "$TOKENIZER_OUT"
fi

if [[ "$DOWNLOAD_CORPORA" == "1" ]]; then
  mkdir -p "$OUT_ROOT/longbench_v2" "$OUT_ROOT/zh_fineweb" "$OUT_ROOT/code_codeparrot"

  echo "=== [1/3] Downloading zai-org/LongBench-v2 (data.json) ==="
  download_one "${HF_ENDPOINT}/datasets/zai-org/LongBench-v2/resolve/main/data.json" \
               "$OUT_ROOT/longbench_v2/data.json"

  echo "=== [2/3] Downloading opencsg/Fineweb-Edu-Chinese-V2.1 (4_5: 0..$((ZH_SHARDS-1))) ==="
  seq 0 $((ZH_SHARDS - 1)) | xargs -P "$JOBS" -I{} bash -c '
    idx=$(printf "%06d" "$1")
    download_one "${HF_ENDPOINT}/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/${idx}.parquet" \
                 "${OUT_ROOT}/zh_fineweb/${idx}.parquet"
  ' _ {}

  echo "=== [3/3] Downloading codeparrot/codeparrot-clean (shards 1..$CODE_SHARDS) ==="
  seq 1 "$CODE_SHARDS" | xargs -P "$JOBS" -I{} bash -c '
    idx=$(printf "%012d" "$1")
    download_one "${HF_ENDPOINT}/datasets/codeparrot/codeparrot-clean/resolve/main/file-${idx}.json.gz" \
                 "${OUT_ROOT}/code_codeparrot/file-${idx}.json.gz"
  ' _ {}

  echo "=== Writing SHA-256 manifest ==="
  (cd "$OUT_ROOT" && find longbench_v2 zh_fineweb code_codeparrot -type f ! -name "*.part" | sort | xargs sha256sum) > "$OUT_ROOT/raw_manifest.sha256"
  echo "All raw corpora ready under $OUT_ROOT"
  du -sh "$OUT_ROOT/longbench_v2" "$OUT_ROOT/zh_fineweb" "$OUT_ROOT/code_codeparrot"
fi
