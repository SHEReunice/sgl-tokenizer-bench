#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

SYNC_ROUTER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sync-router)
      SYNC_ROUTER="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--sync-router /path/to/sgl-router]"
      echo "Env vars: RUST_TOOLCHAIN, CARGO_BUILD_ARGS, BUILD_JOBS"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "$SYNC_ROUTER" ]]; then
  if [[ ! -f "$SYNC_ROUTER/src/tokenizer/adapter.rs" ]]; then
    echo "ERROR: router source not found at $SYNC_ROUTER" >&2
    exit 1
  fi
  echo "Syncing tokenizer adapter sources from $SYNC_ROUTER ..."
  cp "$SYNC_ROUTER/src/tokenizer/adapter.rs" src/adapter.rs
  cp "$SYNC_ROUTER/src/tokenizer/stats.rs" src/stats.rs
  cp "$SYNC_ROUTER/src/off_worker.rs" src/off_worker.rs
  if [[ -f "$SYNC_ROUTER/Cargo.lock" ]]; then
    cp "$SYNC_ROUTER/Cargo.lock" Cargo.lock
  fi
fi

if ! command -v cargo >/dev/null 2>&1; then
  if [[ -x "$HOME/.cargo/bin/cargo" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  else
    echo "ERROR: cargo not found. Install Rust via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
    exit 1
  fi
fi

JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
CARGO_CMD=(cargo)
if [[ -n "${RUST_TOOLCHAIN:-}" ]]; then
  CARGO_CMD+=(+"$RUST_TOOLCHAIN")
fi

EXTRA_ARGS=()
if [[ -n "${CARGO_BUILD_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS=($CARGO_BUILD_ARGS)
fi

echo "Building sgl-router-tok-bench & sgl-router-corpus-prep (jobs=$JOBS) ..."
"${CARGO_CMD[@]}" build --release -j "$JOBS" "${EXTRA_ARGS[@]}"
echo "Built:"
echo "  $(pwd)/target/release/sgl-router-tok-bench"
echo "  $(pwd)/target/release/sgl-router-corpus-prep"
