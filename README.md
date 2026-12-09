# sgl-tokenizer-bench

**English** | [中文](./README_zn.md)

A CPU tokenizer throughput (`req/s`) and single-request latency benchmark suite built directly on the production encoding path of `sgl-router` (`dynamo-tokenizers 4.3.1` / `fastokens 0.3.6` / `tokenizers 0.23.2`).

Run a single command after cloning to automatically: **compile the standalone Rust harness → download the default tokenizer (`deepseek-ai/DeepSeek-V4.1-Flash`) and open-source datasets → build 3-domain 0%-overlap exact-token-length corpora → auto-detect host/container CPU topology → run saturation benchmarks → print a summary table and export CSV, Markdown reports, and PNG charts**.

---

## Key Features

- **Consistent with `sgl-router` Production Path**: Bundles `sgl-router`'s `adapter.rs` / `off_worker.rs` / `stats.rs` directly inside `harness/` with locked crates.io dependencies — builds standalone with zero external repo dependencies.
- **Default Model Tokenizer & Easy Swapping**:
  - Defaults to [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`tokenizer.json`, auto-downloaded to `./data/tokenizers/DeepSeek-V4.1-Flash/tokenizer.json` on first run).
  - Pass `--tokenizer <path>` (or set `TOKENIZER_REPO=<org/repo>`) to benchmark any model's `tokenizer.json` (e.g., DeepSeek, Qwen, Llama). When switching tokenizers, specify a fresh `--corpus-dir` so fixed-token-length samples are re-packed accurately for the new vocabulary.
- **Anti-Cache-Inflation Methodology**:
  - Constructs **0% text-overlap**, domain-pure, round-robin interleaved corpora across 3 open-source LLM domains (`zai-org/LongBench-v2`, `opencsg/Fineweb-Edu-Chinese-V2.1`, and `codeparrot/codeparrot-clean`) with SHA-256 document deduplication and exact token-length verification (within 1% of target length).
  - Disables application L1 cache, `FASTOKENS_INPUT_CACHE`, and `FASTOKENS_SEGMENT_CACHE`, and prevents consecutive same-sample hits per thread.
- **Auto-Adapts to Any CPU or Container**: Inspects `lscpu` intersected with `sched_getaffinity(0)` to detect actual available physical cores and SMT siblings (works cleanly on bare-metal servers, VMs, and cgroup-limited Docker/K8s containers).
- **Two Complementary Modes**:
  - `throughput` (default): Single-instance (`W=1`), full-core concurrent saturation sweep measuring peak **requests/sec (`req/s`)** and **M tokens/sec** across `4K / 32K / 64K / 128K / 256K / 1M` prompt lengths.
  - `single`: Single-request pure encode latency and multi-core speedup scaling (shares the exact same corpus via `--max-samples`).
- **Flexible Backend Selection**: Choose `--backend fast` (`fastokens`, default), `--backend hf` (HuggingFace `tokenizers`), or `--backend both` for side-by-side speedup comparisons.

---

## Requirements

- **OS**: Linux (`lscpu`, `taskset`, `curl`)
- **Rust toolchain**: `cargo` / `rustc` (`>= 1.85` recommended; install via `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`)
- **Python 3.8+**:
  ```bash
  pip install -r requirements.txt
  ```
  > Note: `pyarrow` is only needed when building corpora from raw parquet shards (if missing, `run.sh` automatically installs an isolated copy inside the repo without touching system Python). `numpy` and `matplotlib` are optional — if absent, PNG plotting is skipped gracefully while terminal tables, CSVs, and Markdown reports are still generated.

---

## Quick Start

```bash
# Default run: W=1 full cores, fastokens, DeepSeek-V4.1-Flash tokenizer, 4K / 32K / 64K / 128K / 256K / 1M
./run.sh

# In mainland China, use an HF mirror for faster downloads:
./run.sh --hf-endpoint https://hf-mirror.com
```

### Common Usage Examples

```bash
# Fast smoke run (2–3 min: fewer shards, 4K & 32K lengths)
./run.sh --quick

# Side-by-side comparison: fastokens vs HuggingFace tokenizers
./run.sh --backend both

# Benchmark HuggingFace tokenizers only
./run.sh --backend hf

# Single-request latency & multi-core speedup benchmark (fast vs hf)
./run.sh --mode single --backend both

# Run both single-request latency and concurrent peak throughput
./run.sh --mode all --backend both

# Multi-core scaling ladder (auto-derived from host core count, e.g. 8..N phys + SMT)
./run.sh --profile scaling

# Customize concurrency: by core multiplier (default: mult, total = mult * cores)
./run.sh --conc-values "1 2 4"

# Customize concurrency: by fixed total in-flight requests
./run.sh --conc-mode fixed --conc-values "64 128 256 512"

# Custom core counts, multi-instance W, lengths, or custom tokenizer.json
./run.sh --cores "16 32 64" --workers "1 4" --lengths "4096 32768 131072" \
         --tokenizer /path/to/your/tokenizer.json --model-name MyModel \
         --corpus-dir ./data/corpus_mymodel

# Detached background run (nohup) with checkpoint resume
./run.sh --background --resume
```

> **Reusing existing corpora**: Pass `--corpus-dir /path/to/corpus --tokenizer /path/to/tokenizer.json` to skip downloading and corpus packing and start benchmarking immediately.

---

## Repository Layout

```text
sgl-tokenizer-bench/
├── run.sh                              # Entry point (build -> prepare -> bench -> report)
├── requirements.txt                    # Python dependencies (pyarrow + optional numpy/matplotlib)
├── harness/                            # Standalone Rust benchmark & corpus-packing engine
│   ├── Cargo.toml / Cargo.lock
│   ├── build.sh                        # Standalone build script (optional --sync-router <path>)
│   └── src/
│       ├── main.rs                     # single / concurrent benchmark binary
│       ├── prep.rs                     # 0%-overlap exact-token-length corpus packer
│       ├── adapter.rs                  # sgl-router tokenizer adapter
│       ├── off_worker.rs               # sgl-router block_in_place offload wrapper
│       └── stats.rs                    # Backend & cache state instrumentation
├── data_prep/
│   ├── download_raw_corpora.sh         # Downloads tokenizer.json & 3-domain raw open-source corpora
│   └── prepare_disjoint_corpus.py      # Deduplication + streaming cut + round-robin interleaving
└── bench/
    ├── run_bench.py                    # Unified benchmark orchestrator (throughput / single / all)
    └── plot_bench.py                   # CSV, Markdown report, and PNG chart generator
```

---

## Outputs (default: `./results/`)

- **Terminal Summary Card**: Prints CPU model, available physical/logical cores, peak `req/s`, `M tok/s`, and mean/P95 pure encode latency per prompt length (plus a `fastokens` vs `HF` speedup table when `--backend both`).
- **`results/throughput_<backend>/`**:
  - `summary.csv`, `pivot_measured_req_s.csv`, `pivot_latency_ms.csv`, `pivot_formula_cap_req_s.csv`, `report.md`
  - `fig1_conc_vs_latency.png`, `fig2_conc_vs_measured_req_s.png`, `fig3_conc_vs_formula_req_s.png`, `fig4_peak_req_s_by_length.png` (and `fig5_workers_vs_peak_req_s.png` when testing multiple `W`)
- **`results/single/`**:
  - `single_summary.csv`, `single_comparison.csv` (when both `hf` and `fast` are run), `report.md`
  - `fig1_single_latency_by_cores.png`, `fig2_single_multicore_speedup.png`

---

## Key Options Reference

Run `./run.sh --help` for the full list of options.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `throughput` | `throughput` (peak req/s) / `single` (single-request latency) / `all` |
| `--backend` | `fast` | `fast` (`fastokens`) / `hf` (HuggingFace `tokenizers`) / `both` |
| `--tokenizer` | `./data/tokenizers/DeepSeek-V4.1-Flash/tokenizer.json` | Path to `tokenizer.json` (auto-downloads `deepseek-ai/DeepSeek-V4.1-Flash` if absent; override repo via `TOKENIZER_REPO`) |
| `--model-name` | `DeepSeek-V4.1-Flash` | Display name used in reports and plots |
| `--corpus-dir` | `./data/corpus` | Directory for prepared `<length>.jsonl` files (use a separate dir when changing tokenizers) |
| `--hf-endpoint` | `https://huggingface.co` | HuggingFace base URL (e.g., `https://hf-mirror.com`) |
| `--profile` | `capacity` | `capacity` (full host cores) / `scaling` (multi-core ladder) |
| `--workers` | `1` | Number of independent router process instances `W` |
| `--lengths` | `4096 32768 65536 131072 262144 1048576` | Prompt token lengths to benchmark |
| `--conc-mode` | `mult` | Concurrency mode (`throughput` only): `mult` (`total = mult * cores`) or `fixed` (fixed total concurrency) |
| `--conc-values` | `1 2 3 4 5 6` | Multipliers for `mult` mode (e.g. `"1 2 4"`) or total in-flight requests for `fixed` mode (e.g. `"64 128 256"`) |
| `--no-smt` | off | Exclude full-SMT core count when auto-detecting cores |
| `--use-off-worker` | off | Enable `sgl-router`'s `off_worker::run` path |
| `--bpe-threads` | `auto` | `FASTOKENS_BPE_THREADS` policy: `auto` / `match_cores` / positive integer |
