# sgl-tokenizer-bench

[English](./README.md) | **中文**

面向 `sgl-router`（`dynamo-tokenizers 4.3.1` / `fastokens 0.3.6` / `tokenizers 0.23.2`）的 CPU Tokenizer 吞吐上限与单请求延迟压测套件。

下载后只需一条命令即可自动完成：编译 Rust 压测引擎 → 拉取开源语料与默认分词器（`deepseek-ai/DeepSeek-V4.1-Flash`）→ 构建三域 0% 重叠定长语料 → 自动探测本机 CPU 拓扑并压测 → 输出终端汇总表、CSV、Markdown 报告与图表。

---

## 核心特性

- **与 `sgl-router` 生产编码路径一致**：Rust 压测引擎直接封装 `sgl-router` 的 `adapter.rs` / `off_worker.rs` / `stats.rs`，无额外外部仓依赖，独立可编译。
- **默认模型 Tokenizer 与灵活替换**：
  - 默认使用开源模型 [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 的 `tokenizer.json`（首次运行自动下载到 `./data/tokenizers/DeepSeek-V4.1-Flash/tokenizer.json`）；
  - 支持通过 `--tokenizer <path>`（或环境变量 `TOKENIZER_REPO=<org/repo>`）替换为任意模型的 `tokenizer.json`（如 DeepSeek / Qwen / Llama 等）。更换 tokenizer 时建议同时指定新的 `--corpus-dir`，以便按新词表重新精确切分各长度语料。
- **反缓存失真（真实瓶颈测量）**：
  - 使用开源三域语料（`LongBench-v2` + `FineWeb-Edu-Chinese-V2.1` + `CodeParrot-Clean`），经 SHA-256 文档去重 + 流式切片构建 **0% 文本重叠** 的精确 token 长度数据集；
  - 默认关闭应用层 L1 Cache、关闭 `FASTOKENS_INPUT_CACHE` / `FASTOKENS_SEGMENT_CACHE`，并避免同线程连续碰撞相同文本。
- **自适应任意 CPU / 容器环境**：自动结合 `lscpu` 与 `sched_getaffinity` 探测本机（或容器 cgroup 限核后）的实际物理核与超线程（SMT）拓扑，无需手动改代码。
- **双模式覆盖**：
  - `throughput`（默认）：单实例全核（`W=1`）并发满载扫描，测出每个长度（默认 `4K / 32K / 64K / 128K / 256K / 1M`）下的 **峰值 req/s** 与 **M tok/s**；
  - `single`：单条请求纯编码延迟与多核扩展加速比，与并发压测共享同一套语料（通过 `--max-samples` 采样）。
- **后端自由切换**：通过 `--backend fast | hf | both` 自由选择测 `fastokens`（默认）、HuggingFace `tokenizers` 或两者同台对比。

---

## 环境要求

- **操作系统**：Linux（依赖 `lscpu`、`taskset`、`curl`）
- **Rust 工具链**：`cargo` / `rustc`（建议 `>= 1.85`，可用 `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` 安装）
- **Python 3.8+**：
  ```bash
  pip install -r requirements.txt
  ```
  > 注：`pyarrow` 仅在首次从 parquet 构建语料时需要（若系统未安装，`run.sh` 也会自动在仓库内局部安装，不污染全局 Python）；`numpy` / `matplotlib` 仅用于生成 PNG 图表，未安装时会自动跳过画图并正常输出终端表、CSV 和 Markdown 报告。

---

## 快速开始

```bash
# 1. 默认压测：W=1 单实例全核，fastokens，DeepSeek-V4.1-Flash 分词器，覆盖 4K / 32K / 64K / 128K / 256K / 1M
./run.sh

# 国内服务器建议指定 HF 镜像加速下载分词器和原始语料：
./run.sh --hf-endpoint https://hf-mirror.com
```

### 常用运行方式

```bash
# 快速冒烟测试（2~3 分钟跑通：仅下载少量分片，测 4K / 32K）
./run.sh --quick --hf-endpoint https://hf-mirror.com

# 对比 fastokens vs HuggingFace tokenizers（同台跑并输出加速比表）
./run.sh --backend both

# 只测 HuggingFace tokenizers
./run.sh --backend hf

# 单条请求纯编码延迟 & 多核加速比测试
./run.sh --mode single --backend both

# 全套测试：先跑单条延迟（single），再跑满载吞吐（throughput）
./run.sh --mode all --backend both

# 扫描多档核数扩展曲线（例如 8 / 16 / 32 / 64 / 全物理核 / 全 SMT）
./run.sh --profile scaling

# 自定义并发数：按核数倍数设置（默认 mult 模式，总并发 = 倍数 × 核数）
./run.sh --conc-values "1 2 4"

# 自定义并发数：直接指定固定总并发请求数（fixed 模式）
./run.sh --conc-mode fixed --conc-values "64 128 256 512"

# 自定义核数、多实例 W、长度，或切换其他模型的 tokenizer.json
./run.sh --cores "16 32 64" --workers "1 4" --lengths "4096 32768 131072" \
         --tokenizer /path/to/your/tokenizer.json --model-name MyModel \
         --corpus-dir ./data/corpus_mymodel

# 后台 nohup 运行（SSH 断开不中断，支持 --resume 断点续跑）
./run.sh --background --resume
```

> **如果本机已有预先准备好的语料目录**，直接传 `--corpus-dir /path/to/corpus --tokenizer /path/to/tokenizer.json`，脚本会自动跳过下载和切分，直接进入压测！

---

## 仓库目录结构

```text
sgl-tokenizer-bench/
├── run.sh                              # 顶层入口（编译 -> 准备数据 -> 压测 -> 出报告）
├── requirements.txt                    # Python 依赖（pyarrow + 可选 numpy/matplotlib）
├── harness/                            # 独立可编译的 Rust 压测与语料切分引擎
│   ├── Cargo.toml / Cargo.lock
│   ├── build.sh                        # 独立编译脚本（可选 --sync-router 同步上游）
│   └── src/
│       ├── main.rs                     # single / concurrent 压测主程序
│       ├── prep.rs                     # 0%-overlap 定长语料打包器
│       ├── adapter.rs                  # sgl-router Tokenizer 适配层
│       ├── off_worker.rs               # sgl-router block_in_place 调度封装
│       └── stats.rs                    # 后端与缓存状态统计
├── data_prep/
│   ├── download_raw_corpora.sh         # 自动下载 tokenizer.json 与三域原始开源数据集
│   └── prepare_disjoint_corpus.py      # 去重 + 流式切片 + 三域轮询交错打包
└── bench/
    ├── run_bench.py                    # 统一压测主控（支持 throughput / single / all）
    └── plot_bench.py                   # 自动生成 CSV / Markdown 报告与 PNG 图表
```

---

## 输出产物说明（默认保存在 `./results/`）

- **终端摘要卡片**：运行结束后直接打印本机 CPU 型号、核数以及每个长度下的峰值 `req/s`、`M tok/s`、Mean/P95 纯编码延迟（`--backend both` 时附带 `fastokens` vs `HF` 加速比表）。
- **`results/throughput_<backend>/`**：
  - `summary.csv` / `pivot_measured_req_s.csv` / `pivot_latency_ms.csv` / `pivot_formula_cap_req_s.csv`
  - `report.md`（峰值吞吐摘要与全量明细）
  - `fig1_conc_vs_latency.png`、`fig2_conc_vs_measured_req_s.png`、`fig3_conc_vs_formula_req_s.png`、`fig4_peak_req_s_by_length.png`（多实例时额外生成 `fig5_workers_vs_peak_req_s.png`）
- **`results/single/`**：
  - `single_summary.csv`、`single_comparison.csv`（含 `hf` 与 `fast` 时）、`report.md`
  - `fig1_single_latency_by_cores.png`、`fig2_single_multicore_speedup.png`

---

## 参数速查

运行 `./run.sh --help` 查看完整参数列表。核心开关说明：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--mode` | `throughput` | `throughput`（满载 req/s）/ `single`（单请求延迟）/ `all` |
| `--backend` | `fast` | `fast`（fastokens）/ `hf`（HuggingFace）/ `both`（双后端对比） |
| `--tokenizer` | `./data/tokenizers/DeepSeek-V4.1-Flash/tokenizer.json` | 分词器路径（缺失时自动从 `deepseek-ai/DeepSeek-V4.1-Flash` 下载，可通过 `TOKENIZER_REPO` 覆盖） |
| `--model-name` | `DeepSeek-V4.1-Flash` | 报告与图表中的模型显示名称 |
| `--corpus-dir` | `./data/corpus` | 切分好的定长语料目录（切换不同 tokenizer 时建议单独指定新目录） |
| `--hf-endpoint` | `https://huggingface.co` | HuggingFace 下载地址（国内建议设为 `https://hf-mirror.com`） |
| `--profile` | `capacity` | `capacity`（全核测极限）/ `scaling`（多核阶梯扩展） |
| `--workers` | `1` | 独立进程实例数 `W`（默认单实例 `W=1`） |
| `--lengths` | `4096 32768 65536 131072 262144 1048576` | 测试的 prompt token 长度档位 |
| `--conc-mode` | `mult` | 并发设置模式（仅 `throughput` 生效）：`mult`（按核数倍数）或 `fixed`（固定总并发数） |
| `--conc-values` | `1 2 3 4 5 6` | `mult` 模式下为核数倍数（如 `"1 2 4"`）；`fixed` 模式下为总在途并发数（如 `"64 128 256"`） |
| `--no-smt` | 关闭 | 自动检测核数时只测物理全核，不测超线程全核 |
| `--use-off-worker` | 关闭 | 开启 `sgl-router` 的 `off_worker::run` 路径 |
| `--bpe-threads` | `auto` | `fastokens` BPE 线程策略：`auto` / `match_cores` / 正整数 |
