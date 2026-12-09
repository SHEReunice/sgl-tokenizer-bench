#!/usr/bin/env python3
"""Generate CSV tables, Markdown reports, and optional PNG charts for sgl-tokenizer-bench.
Supports both `throughput` (concurrent req/s) and `single` (single-request latency) result dirs.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

LEN_COLORS = {
    2048: "#66c2a5",
    4096: "#1b9e77",
    8192: "#41b6c4",
    16384: "#2c7fb8",
    32768: "#377eb8",
    65536: "#7570b3",
    131072: "#e7298a",
    262144: "#ff7f00",
    524288: "#a65628",
    1048576: "#e41a1c",
}
FALLBACK_COLORS = ["#1b9e77", "#377eb8", "#7570b3", "#e7298a", "#ff7f00", "#e41a1c", "#a65628", "#666666"]


def fmt_len(n: int) -> str:
    if n >= 1048576 and n % 1048576 == 0:
        return f"{n // 1048576}M"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def fmt_mult(v: float) -> str:
    fv = float(v)
    return f"{int(fv)}x" if fv.is_integer() else f"{fv:g}x"


def fmt_val(v: float) -> str:
    if v >= 1000:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def color_for(length: int, idx: int) -> str:
    return LEN_COLORS.get(length, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def try_import_plotting():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "axes.grid": True,
                "grid.alpha": 0.3,
                "grid.linestyle": "--",
                "axes.spines.top": False,
                "axes.spines.right": False,
                "savefig.dpi": 180,
            }
        )
        return plt, np
    except ImportError:
        return None, None


def phys_cores_from_meta(meta: dict) -> int:
    topo = meta.get("cpu_topology") or {}
    if topo.get("physical_cores"):
        return int(topo["physical_cores"])
    return 0


def cpu_mode_label(k: int, row_mode: str, num_phys: int) -> str:
    if row_mode == "smt" or (num_phys > 0 and k > num_phys):
        return f"{k} (SMT)"
    return f"{k} (Physical)"


def cpu_tick_label(k: int, row_mode: str, num_phys: int) -> str:
    if row_mode == "smt" or (num_phys > 0 and k > num_phys):
        return f"{k}\n(SMT)"
    return f"{k}\n(P)"


# ==============================================================================
# THROUGHPUT MODE REPORT & PLOTS
# ==============================================================================
def render_throughput(res_dir: Path, meta: dict, rows: List[dict], enable_plots: bool) -> None:
    if not rows:
        print(f"[plot_bench] No rows in {res_dir}/summary.json")
        return

    num_phys = phys_cores_from_meta(meta)
    conc_mode = meta.get("conc_mode", "mult")
    backend = meta.get("backend", rows[0].get("backend", "fast"))
    backend_label = "fastokens" if backend == "fast" else "HF tokenizers"
    off_tag = "off_worker=ON" if meta.get("use_off_worker", False) else "off_worker=OFF"
    bpe_tag = f"bpe_threads={meta.get('fastokens_bpe_threads_policy', 'auto')}"
    cfg_tag = f"{off_tag}, {bpe_tag}" if backend == "fast" else off_tag

    # 1. Full long CSV
    csv_cols = [
        "backend",
        "target_tokens",
        "total_cores",
        "cpu_mode",
        "instances",
        "cores_per_inst",
        "conc_mode",
        "conc_level",
        "conc_per_inst",
        "total_concurrency",
        "total_requests",
        "cluster_wall_s",
        "mean_encode_ms",
        "std_encode_ms",
        "p50_encode_ms",
        "p90_encode_ms",
        "p95_encode_ms",
        "p99_encode_ms",
        "mean_queue_wait_ms",
        "p95_queue_wait_ms",
        "measured_req_s",
        "formula_cap_req_s",
        "measured_tok_s",
    ]
    with (res_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(
            rows,
            key=lambda x: (x["target_tokens"], x["total_cores"], x["instances"], float(x["conc_level"])),
        ):
            w.writerow(r)

    lengths = sorted({r["target_tokens"] for r in rows})
    cores_all = sorted({r["total_cores"] for r in rows})
    workers_all = sorted({r["instances"] for r in rows})
    levels_all = sorted({float(r["conc_level"]) for r in rows})
    mode_by_k = {r["total_cores"]: r.get("cpu_mode", "physical") for r in rows}

    idx_map: Dict[Tuple[int, int, float, int], dict] = {
        (r["total_cores"], r["instances"], float(r["conc_level"]), r["target_tokens"]): r for r in rows
    }

    def fmt_lvl(lv: float) -> str:
        return fmt_mult(lv) if conc_mode == "mult" else str(int(lv))

    def write_pivot(metric_key: str, out_name: str, fmt_s: str) -> None:
        header = ["length", "total_cores", "cpu_mode", "instances"] + [fmt_lvl(lv) for lv in levels_all]
        with (res_dir / out_name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for length in lengths:
                for k in cores_all:
                    for inst in workers_all:
                        vals = [
                            format(idx_map[(k, inst, lv, length)][metric_key], fmt_s)
                            if (k, inst, lv, length) in idx_map
                            else ""
                            for lv in levels_all
                        ]
                        if any(vals):
                            w.writerow([fmt_len(length), k, mode_by_k.get(k, "physical"), inst] + vals)

    write_pivot("measured_req_s", "pivot_measured_req_s.csv", ".2f")
    write_pivot("formula_cap_req_s", "pivot_formula_cap_req_s.csv", ".2f")
    write_pivot("mean_encode_ms", "pivot_latency_ms.csv", ".3f")
    write_pivot("mean_queue_wait_ms", "pivot_queue_wait_ms.csv", ".3f")

    # 2. Markdown report
    cpu_info = meta.get("cpu_info", {})
    topo = meta.get("cpu_topology", {})
    md = [
        f"# CPU Tokenizer Throughput Benchmark Report ({backend_label})",
        "",
        f"- **Generated**: `{meta.get('timestamp', '')}`",
        f"- **Host / CPU**: `{cpu_info.get('Model name', 'unknown')}` "
        f"({topo.get('physical_cores', '?')} physical / {topo.get('logical_cpus', '?')} logical CPUs available)",
        f"- **Tokenizer**: `{meta.get('model_name', '')}` (`{meta.get('tokenizer', '')}`)",
        f"- **Backend / Config**: `{backend_label}` | `L1 Cache = 0 MB` | `{cfg_tag}`",
        f"- **Grid**: `Cores K={cores_all}` | `Instances W={workers_all}` | `Conc ({conc_mode})={[fmt_lvl(v) for v in levels_all]}`",
        "",
        "## Peak Throughput Summary (Best Concurrency per Length & Core Count)",
        "",
        "| Length | Cores K | Instances W | Best Conc | Mean Encode (ms) | P50 (ms) | P95 (ms) | Peak Measured (req/s) | Formula Cap (req/s) | Throughput (M tok/s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for length in lengths:
        for k in cores_all:
            for inst in workers_all:
                cands = [idx_map[(k, inst, lv, length)] for lv in levels_all if (k, inst, lv, length) in idx_map]
                if not cands:
                    continue
                best = max(cands, key=lambda x: x["measured_req_s"])
                lvl_desc = (
                    f"{fmt_mult(best['conc_level'])} ({best['total_concurrency']})"
                    if conc_mode == "mult"
                    else f"{best['total_concurrency']}"
                )
                md.append(
                    f"| {fmt_len(length)} | {cpu_mode_label(k, best.get('cpu_mode', ''), num_phys)} | {inst} | {lvl_desc} | "
                    f"{best['mean_encode_ms']:.3f} | {best['p50_encode_ms']:.3f} | {best['p95_encode_ms']:.3f} | "
                    f"**{best['measured_req_s']:.1f}** | {best['formula_cap_req_s']:.1f} | {best['measured_tok_s'] / 1e6:.2f} |"
                )

    md += [
        "",
        "## Full Results Table",
        "",
        "| Length | K | Mode | W | Conc Level | Total Conc | Mean ms | P50 ms | P95 ms | Queue ms | Measured req/s | Formula req/s |",
        "| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(
        rows,
        key=lambda x: (x["target_tokens"], x["total_cores"], x["instances"], float(x["conc_level"])),
    ):
        md.append(
            f"| {fmt_len(r['target_tokens'])} | {r['total_cores']} | {r['cpu_mode']} | {r['instances']} | "
            f"{fmt_lvl(r['conc_level'])} | {r['total_concurrency']} | {r['mean_encode_ms']:.3f} | "
            f"{r['p50_encode_ms']:.3f} | {r['p95_encode_ms']:.3f} | {r['mean_queue_wait_ms']:.3f} | "
            f"{r['measured_req_s']:.1f} | {r['formula_cap_req_s']:.1f} |"
        )
    (res_dir / "report.md").write_text("\n".join(md) + "\n")

    if not enable_plots:
        return
    plt, np = try_import_plotting()
    if plt is None:
        print("[plot_bench] matplotlib/numpy not installed; skipping PNG plots (CSV & report.md generated).")
        return

    subtitle = f"Tokenizer: {meta.get('model_name')} | {backend_label} ({cfg_tag}) | CPU: {cpu_info.get('Model name', '')}"
    primary_w = 1 if 1 in workers_all else workers_all[0]

    def plot_fixed_cores(metric_key: str, ylabel: str, title: str, out_name: str, inst_w: int) -> None:
        ks = sorted({r["total_cores"] for r in rows if r["instances"] == inst_w})
        if not ks:
            return
        ncols = min(3, len(ks))
        nrows = math.ceil(len(ks) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.6 * nrows), squeeze=False)
        handles_l = labels_l = None
        for idx, k in enumerate(ks):
            ax = axes[idx // ncols][idx % ncols]
            lvs = sorted({float(r["conc_level"]) for r in rows if r["total_cores"] == k and r["instances"] == inst_w})
            x = np.arange(len(lvs))
            all_ys = []
            for li, length in enumerate(lengths):
                ys = [idx_map[(k, inst_w, lv, length)][metric_key] if (k, inst_w, lv, length) in idx_map else np.nan for lv in lvs]
                c = color_for(length, li)
                ax.plot(x, ys, marker="o", linewidth=2.0, markersize=4.5, color=c, label=fmt_len(length))
                for xi, yi in zip(x, ys):
                    if not np.isnan(yi):
                        all_ys.append(yi)
                        ax.annotate(
                            fmt_val(yi),
                            (xi, yi),
                            textcoords="offset points",
                            xytext=(0, 5),
                            ha="center",
                            fontsize=6.6,
                            color=c,
                            bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.68),
                        )
            ax.set_title(f"Cores K = {cpu_mode_label(k, mode_by_k.get(k, ''), num_phys)}, W = {inst_w}")
            ax.set_xticks(x)
            if conc_mode == "mult":
                ax.set_xticklabels([f"{fmt_mult(lv)}\n({int(round(lv * k))})" for lv in lvs], fontsize=7.5)
                ax.set_xlabel("Concurrency Multiplier (Total Conc)")
            else:
                ax.set_xticklabels([f"{int(lv)}" for lv in lvs], fontsize=8)
                ax.set_xlabel("Total Cluster Concurrency")
            ax.set_ylabel(ylabel)
            pos = [y for y in all_ys if y > 0]
            if pos and (max(pos) / min(pos) > 5.0 or len(lengths) > 2):
                ax.set_yscale("log")
                ax.set_ylim(min(pos) * 0.65, max(pos) * 1.7)
            if handles_l is None:
                handles_l, labels_l = ax.get_legend_handles_labels()
        for idx in range(len(ks), nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)
        if handles_l:
            fig.legend(
                handles_l,
                labels_l,
                title="Prompt Length",
                loc="upper center",
                bbox_to_anchor=(0.5, 0.945),
                ncol=min(len(lengths), 6),
                frameon=True,
                fontsize=8.5,
            )
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)
        fig.text(0.5, 0.008, subtitle, ha="center", fontsize=8.5, color="#444444")
        fig.tight_layout(rect=[0, 0.025, 1, 0.89])
        fig.savefig(res_dir / out_name)
        plt.close(fig)

    plot_fixed_cores("mean_encode_ms", "Mean Pure Encode Latency (ms, log)", f"Pure Encode Latency vs Concurrency (W={primary_w})", "fig1_conc_vs_latency.png", primary_w)
    plot_fixed_cores("measured_req_s", "Measured Throughput (req/s, log)", f"Measured Peak Throughput vs Concurrency (W={primary_w})", "fig2_conc_vs_measured_req_s.png", primary_w)
    plot_fixed_cores("formula_cap_req_s", "Formula Throughput K*1000/mean_ms (req/s, log)", f"Formula Throughput vs Concurrency (W={primary_w})", "fig3_conc_vs_formula_req_s.png", primary_w)

    # Fig 4: Peak req/s bar chart across prompt lengths (one series per K at primary_w)
    ks_p = sorted({r["total_cores"] for r in rows if r["instances"] == primary_w})
    if ks_p:
        fig, ax = plt.subplots(figsize=(max(8.0, 1.5 * len(lengths)), 5.2))
        x = np.arange(len(lengths))
        width = 0.78 / max(1, len(ks_p))
        for ki, k in enumerate(ks_p):
            peaks = []
            for length in lengths:
                cands = [idx_map[(k, primary_w, lv, length)]["measured_req_s"] for lv in levels_all if (k, primary_w, lv, length) in idx_map]
                peaks.append(max(cands) if cands else 0.0)
            offset = (ki - (len(ks_p) - 1) / 2.0) * width
            bars = ax.bar(x + offset, peaks, width=width * 0.92, label=f"K={cpu_mode_label(k, mode_by_k.get(k, ''), num_phys)}")
            for b, val in zip(bars, peaks):
                if val > 0:
                    ax.annotate(
                        fmt_val(val),
                        (b.get_x() + b.get_width() / 2.0, val),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([fmt_len(l) for l in lengths], fontsize=9.5)
        ax.set_xlabel("Prompt Length (tokens)")
        ax.set_ylabel("Peak Measured Throughput (req/s, log)")
        ax.set_yscale("log")
        ax.set_title(f"Peak CPU Tokenizer Throughput per Prompt Length (W={primary_w})")
        ax.legend(frameon=True, fontsize=8.5)
        fig.text(0.5, 0.01, subtitle, ha="center", fontsize=8.5, color="#444444")
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        fig.savefig(res_dir / "fig4_peak_req_s_by_length.png")
        plt.close(fig)

    # Fig 5: Multi-instance W comparison if len(workers_all) > 1
    if len(workers_all) > 1:
        ncols = min(3, len(cores_all))
        nrows = math.ceil(len(cores_all) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.6 * nrows), squeeze=False)
        handles_l = labels_l = None
        for idx, k in enumerate(cores_all):
            ax = axes[idx // ncols][idx % ncols]
            ws = sorted({r["instances"] for r in rows if r["total_cores"] == k})
            x = np.arange(len(ws))
            for li, length in enumerate(lengths):
                ys = []
                for inst in ws:
                    cands = [idx_map[(k, inst, lv, length)]["measured_req_s"] for lv in levels_all if (k, inst, lv, length) in idx_map]
                    ys.append(max(cands) if cands else np.nan)
                c = color_for(length, li)
                ax.plot(x, ys, marker="o", linewidth=2.0, color=c, label=fmt_len(length))
            ax.set_title(f"Fixed Cores K = {cpu_mode_label(k, mode_by_k.get(k, ''), num_phys)}")
            ax.set_xticks(x)
            ax.set_xticklabels([f"W={w}" for w in ws], fontsize=8)
            ax.set_xlabel("Independent Router Instances W")
            ax.set_ylabel("Peak Measured Throughput (req/s, log)")
            ax.set_yscale("log")
            if handles_l is None:
                handles_l, labels_l = ax.get_legend_handles_labels()
        for idx in range(len(cores_all), nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)
        if handles_l:
            fig.legend(
                handles_l,
                labels_l,
                title="Prompt Length",
                loc="upper center",
                bbox_to_anchor=(0.5, 0.945),
                ncol=min(len(lengths), 6),
                frameon=True,
            )
        fig.suptitle("Multi-Instance Scaling: Peak Throughput vs Instances W", fontsize=12.5, fontweight="bold", y=0.99)
        fig.text(0.5, 0.008, subtitle, ha="center", fontsize=8.5, color="#444444")
        fig.tight_layout(rect=[0, 0.025, 1, 0.89])
        fig.savefig(res_dir / "fig5_workers_vs_peak_req_s.png")
        plt.close(fig)


# ==============================================================================
# SINGLE MODE REPORT & PLOTS
# ==============================================================================
def render_single(res_dir: Path, meta: dict, rows: List[dict], enable_plots: bool) -> None:
    if not rows:
        print(f"[plot_bench] No rows in {res_dir}/summary.json")
        return

    num_phys = phys_cores_from_meta(meta)
    backends = sorted({r["backend"] for r in rows})
    cores_all = sorted({r["cores"] for r in rows})
    lengths = sorted({r["target_tokens"] for r in rows})
    mode_by_k = {r["cores"]: r.get("cpu_mode", "physical") for r in rows}

    cols = [
        "backend", "resolved_backend", "cores", "cpu_mode", "target_tokens",
        "corpus_samples", "total_requests", "mean_ms", "std_ms", "min_ms",
        "p50_ms", "p90_ms", "p95_ms", "p99_ms", "max_ms",
        "throughput_req_s", "throughput_tok_s",
    ]
    with (res_dir / "single_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["target_tokens"], x["cores"], x["backend"])):
            w.writerow(r)

    idx_map = {(r["backend"], r["cores"], r["target_tokens"]): r for r in rows}
    cpu_info = meta.get("cpu_info", {})
    topo = meta.get("cpu_topology", {})

    md = [
        "# Single-Request Tokenizer Latency Benchmark Report",
        "",
        f"- **Generated**: `{meta.get('timestamp', '')}`",
        f"- **Host / CPU**: `{cpu_info.get('Model name', 'unknown')}` "
        f"({topo.get('physical_cores', '?')} physical / {topo.get('logical_cpus', '?')} logical CPUs available)",
        f"- **Tokenizer**: `{meta.get('model_name', '')}` (`{meta.get('tokenizer', '')}`)",
        f"- **Backends**: `{backends}` | **Max Samples / Length**: `{meta.get('max_samples', 'all')}`",
        "",
    ]

    if "hf" in backends and "fast" in backends:
        comp_rows = []
        md += [
            "## Fastokens vs HF Tokenizers Comparison",
            "",
            "| Length | Cores | HF Mean (ms) | Fast Mean (ms) | Speedup (HF/Fast) | Fast P95 (ms) | Fast M tok/s |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for length in lengths:
            for c in cores_all:
                r_hf = idx_map.get(("hf", c, length))
                r_fast = idx_map.get(("fast", c, length))
                if not (r_hf and r_fast):
                    continue
                speedup = r_hf["mean_ms"] / r_fast["mean_ms"] if r_fast["mean_ms"] > 0 else 0.0
                comp_rows.append(
                    {
                        "length": length,
                        "cores": c,
                        "cpu_mode": mode_by_k.get(c, "physical"),
                        "hf_mean_ms": f"{r_hf['mean_ms']:.3f}",
                        "fast_mean_ms": f"{r_fast['mean_ms']:.3f}",
                        "speedup": f"{speedup:.2f}",
                        "fast_p95_ms": f"{r_fast['p95_ms']:.3f}",
                        "fast_m_tok_s": f"{r_fast['throughput_tok_s'] / 1e6:.2f}",
                    }
                )
                md.append(
                    f"| {fmt_len(length)} | {cpu_mode_label(c, mode_by_k.get(c, ''), num_phys)} | "
                    f"{r_hf['mean_ms']:.3f} | {r_fast['mean_ms']:.3f} | **{speedup:.2f}x** | "
                    f"{r_fast['p95_ms']:.3f} | {r_fast['throughput_tok_s'] / 1e6:.2f} |"
                )
        with (res_dir / "single_comparison.csv").open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["length", "cores", "cpu_mode", "hf_mean_ms", "fast_mean_ms", "speedup", "fast_p95_ms", "fast_m_tok_s"],
            )
            w.writeheader()
            w.writerows(comp_rows)
        md.append("")

    md += [
        "## Full Single-Request Results",
        "",
        "| Length | Cores | Backend | Mean (ms) | P50 (ms) | P95 (ms) | 1-Req Rate (req/s) | Throughput (M tok/s) |",
        "| ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in sorted(rows, key=lambda x: (x["target_tokens"], x["cores"], x["backend"])):
        md.append(
            f"| {fmt_len(r['target_tokens'])} | {cpu_mode_label(r['cores'], r.get('cpu_mode', ''), num_phys)} | "
            f"`{r['backend']}` | {r['mean_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
            f"{r['throughput_req_s']:.2f} | {r['throughput_tok_s'] / 1e6:.2f} |"
        )
    (res_dir / "report.md").write_text("\n".join(md) + "\n")

    if not enable_plots:
        return
    plt, np = try_import_plotting()
    if plt is None:
        print("[plot_bench] matplotlib/numpy not installed; skipping PNG plots (CSV & report.md generated).")
        return

    subtitle = f"Tokenizer: {meta.get('model_name')} | CPU: {cpu_info.get('Model name', '')}"
    x = np.arange(len(cores_all))
    x_labels = [cpu_tick_label(c, mode_by_k.get(c, ""), num_phys) for c in cores_all]

    ncols = min(3, len(lengths))
    nrows = math.ceil(len(lengths) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False)
    for idx, length in enumerate(lengths):
        ax = axes[idx // ncols][idx % ncols]
        for b, color, marker, label in [
            ("hf", "#d95f02", "s", "HF tokenizers"),
            ("fast", "#1b9e77", "o", "fastokens"),
        ]:
            if b not in backends:
                continue
            ys = [idx_map[(b, c, length)]["mean_ms"] if (b, c, length) in idx_map else np.nan for c in cores_all]
            ax.plot(x, ys, marker=marker, linewidth=2.0, color=color, label=label)
            for xi, yi in zip(x, ys):
                if not np.isnan(yi):
                    ax.annotate(fmt_val(yi), (xi, yi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=color)
        ax.set_title(f"Prompt Length = {fmt_len(length)}")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=7.5)
        ax.set_xlabel("CPU Cores")
        ax.set_ylabel("Mean Pure Encode Latency (ms)")
        if "hf" in backends and "fast" in backends:
            ax.set_yscale("log")
        ax.legend(fontsize=8)
    for idx in range(len(lengths), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    fig.suptitle("Single-Request Pure Encode Latency vs CPU Cores", fontsize=12.5, fontweight="bold", y=0.99)
    fig.text(0.5, 0.008, subtitle, ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=[0, 0.025, 1, 0.94])
    fig.savefig(res_dir / "fig1_single_latency_by_cores.png")
    plt.close(fig)

    if "fast" in backends and len(cores_all) > 1:
        base_c = cores_all[0]
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        for li, length in enumerate(lengths):
            base = idx_map.get(("fast", base_c, length))
            if not base or base["mean_ms"] <= 0:
                continue
            ys = [
                base["mean_ms"] / idx_map[("fast", c, length)]["mean_ms"]
                if ("fast", c, length) in idx_map and idx_map[("fast", c, length)]["mean_ms"] > 0
                else np.nan
                for c in cores_all
            ]
            ax.plot(x, ys, marker="o", linewidth=2.0, color=color_for(length, li), label=fmt_len(length))
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_xlabel("CPU Cores")
        ax.set_ylabel(f"Speedup vs {base_c} Core(s)")
        ax.set_title("Single-Request Multi-Core Speedup (fastokens)")
        ax.legend(title="Prompt Length", frameon=True, fontsize=8.5)
        fig.text(0.5, 0.01, subtitle, ha="center", fontsize=8.5, color="#444444")
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        fig.savefig(res_dir / "fig2_single_multicore_speedup.png")
        plt.close(fig)


def generate_all(res_dir: Path, enable_plots: bool = True) -> None:
    meta_path = res_dir / "metadata.json"
    summary_path = res_dir / "summary.json"
    if not meta_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"Expected metadata.json and summary.json under {res_dir}")
    meta = json.loads(meta_path.read_text())
    rows = json.loads(summary_path.read_text())
    mode = meta.get("mode", "throughput")
    if mode == "single":
        render_single(res_dir, meta, rows, enable_plots=enable_plots)
    else:
        render_throughput(res_dir, meta, rows, enable_plots=enable_plots)
    print(f"[plot_bench] Generated report & artifacts in {res_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate CSV/Markdown/PNG artifacts from benchmark results")
    ap.add_argument("res_dir", type=Path)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    generate_all(args.res_dir, enable_plots=not args.no_plot)


if __name__ == "__main__":
    main()
