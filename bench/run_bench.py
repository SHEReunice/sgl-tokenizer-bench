#!/usr/bin/env python3
"""
Unified CPU Tokenizer Benchmark Runner for sgl-tokenizer-bench.

Modes:
  - throughput (default): Concurrent saturation sweep measuring peak CPU req/s
                          (default W=1 single instance, full host cores, 4K..1M)
  - single              : Single-request pure encode latency & multi-core scaling
                          (shares the exact same 3-domain corpus via --max-samples)
  - all                 : Run `single` then `throughput`

Backends:
  - fast (default)      : fastokens (sgl-router default)
  - hf                  : HuggingFace tokenizers
  - both                : Run both `fast` and `hf` and print speedup comparison
"""
import argparse
import csv
import datetime
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = str(REPO_ROOT / "harness" / "target" / "release" / "sgl-router-tok-bench")
DEFAULT_TOKENIZER = str(REPO_ROOT / "data" / "tokenizers" / "DeepSeek-V4.1-Flash" / "tokenizer.json")
DEFAULT_CORPUS_DIR = str(REPO_ROOT / "data" / "corpus")
DEFAULT_OUT_DIR = str(REPO_ROOT / "results")
DEFAULT_LENGTHS = [4096, 32768, 65536, 131072, 262144, 1048576]
DEFAULT_CONC_VALUES = [1, 2, 3, 4, 5, 6]


def fmt_len(n: int) -> str:
    if n >= 1048576 and n % 1048576 == 0:
        return f"{n // 1048576}M"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def fmt_mult(v: float) -> str:
    fv = float(v)
    return f"{int(fv)}x" if fv.is_integer() else f"{fv:g}x"


def discover_topology() -> Tuple[List[List[int]], Dict[str, str]]:
    """Discover physical cores & SMT siblings within the current process affinity mask."""
    try:
        allowed_cpus = set(os.sched_getaffinity(0))
    except Exception:
        allowed_cpus = set(range(os.cpu_count() or 1))

    ordered_cores: List[List[int]] = []
    info: Dict[str, str] = {"hostname": platform.node(), "arch": platform.machine()}

    if shutil.which("lscpu"):
        try:
            out = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
            by_core: Dict[Tuple[int, int], List[int]] = {}
            for line in out.splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                cpu = int(parts[0])
                if cpu not in allowed_cpus:
                    continue
                core = int(parts[1]) if parts[1].strip().isdigit() else cpu
                sock = int(parts[2]) if parts[2].strip().isdigit() else 0
                by_core.setdefault((sock, core), []).append(cpu)
            ordered_cores = [sorted(by_core[k]) for k in sorted(by_core.keys())]

            lscpu_txt = subprocess.check_output(["lscpu"], text=True)
            for line in lscpu_txt.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    if k in (
                        "Model name",
                        "CPU(s)",
                        "Core(s) per socket",
                        "Socket(s)",
                        "Thread(s) per core",
                        "NUMA node(s)",
                    ):
                        info[k] = v.strip()
        except Exception:
            ordered_cores = []

    if not ordered_cores:
        ordered_cores = [[c] for c in sorted(allowed_cpus)]
        info.setdefault("Model name", platform.processor() or platform.machine())

    return ordered_cores, info


def format_cpu_list(cpus: List[int]) -> str:
    cpus = sorted(cpus)
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = c
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def default_cores_throughput(
    num_phys: int, total_logical: int, profile: str, include_smt: bool
) -> List[int]:
    if profile == "scaling":
        if num_phys < 8:
            cands = sorted({1, max(1, num_phys // 2), num_phys})
        else:
            cands = [c for c in [8, 16, 32, 64, 96, 128, 192, 256] if c < num_phys] + [num_phys]
        if include_smt and total_logical > num_phys:
            cands.append(total_logical)
        return sorted(set(cands))
    # Default "capacity" profile: full physical cores (+ full logical if SMT enabled)
    cores = [num_phys]
    if include_smt and total_logical > num_phys:
        cores.append(total_logical)
    return cores


def default_cores_single(
    num_phys: int, total_logical: int, quick: bool, include_smt: bool
) -> List[int]:
    if quick:
        cores = sorted({1, min(8, num_phys), num_phys})
    else:
        cands = [c for c in [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192] if c < num_phys] + [num_phys]
        cores = sorted(set(cands))
        if include_smt and total_logical > num_phys:
            cores.append(total_logical)
    return cores


def partition_masks(
    total_cores: int, instances: int, ordered_cores: List[List[int]]
) -> Tuple[List[str], str, int]:
    num_phys = len(ordered_cores)
    total_logical = sum(len(c) for c in ordered_cores)
    if total_cores <= num_phys:
        assert total_cores % instances == 0, f"K={total_cores} not divisible by W={instances}"
        per_inst = total_cores // instances
        primaries = [c[0] for c in ordered_cores[:total_cores]]
        masks = [
            format_cpu_list(primaries[i * per_inst : (i + 1) * per_inst])
            for i in range(instances)
        ]
        return masks, "physical", per_inst
    if total_cores == total_logical:
        assert num_phys % instances == 0, (
            f"SMT mode requires physical cores ({num_phys}) divisible by W={instances}"
        )
        phys_per_inst = num_phys // instances
        masks = []
        for i in range(instances):
            slice_cores = ordered_cores[i * phys_per_inst : (i + 1) * phys_per_inst]
            flat = [cpu for pair in slice_cores for cpu in pair]
            masks.append(format_cpu_list(flat))
        return masks, "smt", total_cores // instances
    if total_cores < total_logical and instances == 1:
        primaries = [c[0] for c in ordered_cores]
        siblings = [cpu for pair in ordered_cores for cpu in pair[1:]]
        chosen = primaries + siblings[: total_cores - num_phys]
        return [format_cpu_list(chosen)], "smt", total_cores
    raise ValueError(
        f"Unsupported combination K={total_cores}, W={instances} "
        f"(host has {num_phys} physical / {total_logical} logical CPUs)"
    )


def valid_pairs(
    cores_list: List[int], workers_list: List[int], ordered_cores: List[List[int]]
) -> List[Tuple[int, int]]:
    num_phys = len(ordered_cores)
    total_logical = sum(len(c) for c in ordered_cores)
    pairs = []
    for k in cores_list:
        for w in workers_list:
            if k <= num_phys:
                if w <= k and k % w == 0:
                    pairs.append((k, w))
            elif k == total_logical:
                if w <= num_phys and num_phys % w == 0:
                    pairs.append((k, w))
            elif k < total_logical and w == 1:
                pairs.append((k, w))
    return pairs


def read_encode_and_queue_from_csv(path: Path) -> Tuple[List[float], List[float]]:
    enc = []
    qw = []
    with path.open("r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            qw.append(float(row["queue_wait_ms"]))
            enc.append(float(row["encode_ms"]))
    return enc, qw


def percentile_sorted(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = round((len(sorted_vals) - 1) * p)
    return sorted_vals[min(max(idx, 0), len(sorted_vals) - 1)]


def build_base_env(policy: str, cores_per_inst: int) -> Dict[str, str]:
    env = os.environ.copy()
    env.pop("FASTOKENS_INPUT_CACHE", None)
    env.pop("FASTOKENS_SEGMENT_CACHE", None)
    if policy == "auto":
        env.pop("FASTOKENS_BPE_THREADS", None)
    elif policy == "match_cores":
        env["FASTOKENS_BPE_THREADS"] = str(cores_per_inst)
    else:
        env["FASTOKENS_BPE_THREADS"] = str(int(policy))
    return env


def wrap_taskset(mask: str, cmd: List[str]) -> List[str]:
    if shutil.which("taskset"):
        return ["taskset", "-c", mask] + cmd
    return cmd


# ==============================================================================
# THROUGHPUT MODE
# ==============================================================================
def run_throughput_for_backend(
    args: argparse.Namespace,
    backend: str,
    ordered_cores: List[List[int]],
    cpu_info: Dict[str, str],
    cores_list: List[int],
    out_dir: Path,
) -> List[dict]:
    corpus_dir = Path(args.corpus_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    num_phys = len(ordered_cores)
    total_logical = sum(len(c) for c in ordered_cores)
    pairs = valid_pairs(cores_list, args.workers, ordered_cores)
    if not pairs:
        raise ValueError(
            f"No valid (K, W) pairs for cores={cores_list}, workers={args.workers} "
            f"(host has {num_phys} phys / {total_logical} logical CPUs)"
        )

    conc_levels = [int(v) if float(v).is_integer() else float(v) for v in args.conc_values]
    metadata = {
        "mode": "throughput",
        "backend": backend,
        "conc_mode": args.conc_mode,
        "conc_values": conc_levels,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_name": args.model_name,
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "corpus_dir": str(corpus_dir.resolve()),
        "l1_cache_mb": 0,
        "use_off_worker": args.use_off_worker,
        "fastokens_bpe_threads_policy": args.fastokens_bpe_threads,
        "rounds": args.rounds,
        "target_duration_s": args.target_duration_s,
        "warmup_runs": args.warmup_runs,
        "cores": cores_list,
        "workers": args.workers,
        "pairs": pairs,
        "lengths": args.lengths,
        "cpu_topology": {"physical_cores": num_phys, "logical_cpus": total_logical},
        "cpu_info": cpu_info,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    summary_path = out_dir / "summary.json"
    rows: List[dict] = []
    completed = set()
    if args.resume and summary_path.is_file():
        rows = json.loads(summary_path.read_text())
        for r in rows:
            completed.add((r["total_cores"], r["instances"], float(r["conc_level"]), r["target_tokens"]))
        print(f"[resume:{backend}] Loaded {len(rows)} completed points from {summary_path}", flush=True)

    plan = []
    for length in args.lengths:
        for k, w in pairs:
            for lv in conc_levels:
                if args.conc_mode == "fixed":
                    if int(lv) % w != 0 or int(lv) < w:
                        continue
                plan.append((length, k, w, lv))

    total_points = len(plan)
    done_idx = 0
    for length, k, w, lv in plan:
        done_idx += 1
        key = (k, w, float(lv), length)
        if key in completed:
            print(f"[{done_idx:3d}/{total_points}] [skip] backend={backend} K={k} W={w} len={length} conc={lv}", flush=True)
            continue

        corpus_path = corpus_dir / f"{length}.jsonl"
        if not corpus_path.is_file():
            raise FileNotFoundError(
                f"Corpus file missing: {corpus_path}\n"
                f"Generate it first via data_prep/prepare_disjoint_corpus.py --lengths {length}"
            )

        masks, cpu_mode, cores_per_inst = partition_masks(k, w, ordered_cores)
        if args.conc_mode == "mult":
            conc_per_inst = max(1, int(round(float(lv) * cores_per_inst)))
            level_tag = f"m{str(lv).replace('.', 'p')}"
        else:
            conc_per_inst = int(lv) // w
            level_tag = f"c{int(lv)}"
        total_conc = w * conc_per_inst

        point_tag = f"K{k}_W{w}_len{length}_{level_tag}"
        point_raw_dir = raw_dir / point_tag
        point_raw_dir.mkdir(parents=True, exist_ok=True)
        sync_dir = Path(tempfile.mkdtemp(prefix=f"sgl_bench_{point_tag}_"))
        barrier_file = sync_dir / "go.barrier"

        print(
            f"[{done_idx:3d}/{total_points}] backend={backend:4s} K={k:3d}({cpu_mode[:4]}) W={w:2d} "
            f"len={fmt_len(length):>4s} conc={lv} (inst={conc_per_inst}, total={total_conc})",
            flush=True,
        )

        try:
            procs = []
            ready_files = []
            csv_files = []
            for i in range(w):
                rf = sync_dir / f"ready_{i}"
                cf = point_raw_dir / f"inst_{i}.csv"
                ready_files.append(rf)
                csv_files.append(cf)
                cmd = wrap_taskset(
                    masks[i],
                    [
                        args.bin,
                        "--mode", "concurrent",
                        "--backend", backend,
                        "--tokenizer", args.tokenizer,
                        "--corpus", str(corpus_path),
                        "--l1-cache-mb", "0",
                        "--workers", str(cores_per_inst),
                        "--concurrency", str(conc_per_inst),
                        "--rounds", str(args.rounds),
                        "--target-duration-s", str(args.target_duration_s),
                        "--warmup-runs", str(args.warmup_runs),
                        "--seed-offset", str(i * 1009 + 17),
                        "--ready-file", str(rf),
                        "--barrier-file", str(barrier_file),
                        "--out-csv", str(cf),
                    ],
                )
                if args.use_off_worker:
                    cmd.append("--use-off-worker")
                if args.no_verify_tokens:
                    cmd.append("--no-verify-tokens")
                env = build_base_env(args.fastokens_bpe_threads, cores_per_inst)
                procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

            t_wait = time.time()
            while True:
                if all(rf.exists() for rf in ready_files):
                    break
                for i, p in enumerate(procs):
                    if p.poll() is not None and not ready_files[i].exists():
                        out_s, err_s = p.communicate()
                        for q in procs:
                            if q.poll() is None:
                                q.kill()
                        raise RuntimeError(f"Instance {i} exited early (rc={p.returncode}):\n{out_s}\n{err_s}")
                if time.time() - t_wait > 600:
                    for q in procs:
                        if q.poll() is None:
                            q.kill()
                    raise TimeoutError(f"Timed out waiting for {w} instances to warm up for {point_tag}")
                time.sleep(0.02)

            barrier_file.write_text("go\n")

            inst_summaries = []
            for i, p in enumerate(procs):
                out_s, err_s = p.communicate()
                if p.returncode != 0:
                    raise RuntimeError(f"Instance {i} failed (rc={p.returncode}):\n{out_s}\n{err_s}")
                lines = [ln for ln in out_s.strip().splitlines() if ln.strip().startswith("{")]
                if not lines:
                    raise RuntimeError(f"No JSON summary from instance {i}:\n{out_s}\n{err_s}")
                inst_summaries.append(json.loads(lines[-1]))

            all_enc: List[float] = []
            all_qw: List[float] = []
            with ThreadPoolExecutor(max_workers=min(w, 16)) as pool:
                for enc_i, qw_i in pool.map(read_encode_and_queue_from_csv, csv_files):
                    all_enc.extend(enc_i)
                    all_qw.extend(qw_i)

            all_enc.sort()
            all_qw.sort()
            total_reqs = len(all_enc)
            mean_ms = sum(all_enc) / total_reqs
            var = sum((x - mean_ms) ** 2 for x in all_enc) / total_reqs
            std_ms = math.sqrt(var)
            p50_ms = percentile_sorted(all_enc, 0.50)
            p90_ms = percentile_sorted(all_enc, 0.90)
            p95_ms = percentile_sorted(all_enc, 0.95)
            p99_ms = percentile_sorted(all_enc, 0.99)
            mean_qw_ms = sum(all_qw) / total_reqs
            p95_qw_ms = percentile_sorted(all_qw, 0.95)

            min_start = min(s["start_epoch_s"] for s in inst_summaries)
            max_end = max(s["end_epoch_s"] for s in inst_summaries)
            cluster_wall_s = max(max_end - min_start, 1e-9)
            measured_req_s = total_reqs / cluster_wall_s
            total_tokio_workers = w * cores_per_inst
            formula_cap_req_s = (total_tokio_workers * 1000.0) / mean_ms if mean_ms > 0 else 0.0
            measured_tok_s = (total_reqs * length) / cluster_wall_s

            row = {
                "backend": backend,
                "target_tokens": length,
                "total_cores": k,
                "cpu_mode": cpu_mode,
                "instances": w,
                "cores_per_inst": cores_per_inst,
                "conc_mode": args.conc_mode,
                "conc_level": lv,
                "conc_per_inst": conc_per_inst,
                "total_concurrency": total_conc,
                "total_requests": total_reqs,
                "cluster_wall_s": cluster_wall_s,
                "mean_encode_ms": mean_ms,
                "std_encode_ms": std_ms,
                "p50_encode_ms": p50_ms,
                "p90_encode_ms": p90_ms,
                "p95_encode_ms": p95_ms,
                "p99_encode_ms": p99_ms,
                "mean_queue_wait_ms": mean_qw_ms,
                "p95_queue_wait_ms": p95_qw_ms,
                "measured_req_s": measured_req_s,
                "formula_cap_req_s": formula_cap_req_s,
                "measured_tok_s": measured_tok_s,
                "fastokens_bpe_threads_policy": args.fastokens_bpe_threads,
                "masks": masks,
            }
            rows.append(row)
            completed.add(key)
            print(
                f"    -> reqs={total_reqs:6d} wall={cluster_wall_s:.2f}s "
                f"enc={mean_ms:7.3f}ms (p95={p95_ms:7.3f}ms) "
                f"measured={measured_req_s:9.1f} req/s ({measured_tok_s/1e6:6.2f} M tok/s)",
                flush=True,
            )
            summary_path.write_text(json.dumps(rows, indent=2) + "\n")
        finally:
            shutil.rmtree(sync_dir, ignore_errors=True)

    return rows


# ==============================================================================
# SINGLE-REQUEST MODE (Step 1)
# ==============================================================================
def run_single_mode(
    args: argparse.Namespace,
    backends: List[str],
    ordered_cores: List[List[int]],
    cpu_info: Dict[str, str],
    cores_list: List[int],
    out_dir: Path,
) -> List[dict]:
    corpus_dir = Path(args.corpus_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    num_phys = len(ordered_cores)
    total_logical = sum(len(c) for c in ordered_cores)
    metadata = {
        "mode": "single",
        "backends": backends,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "model_name": args.model_name,
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "corpus_dir": str(corpus_dir.resolve()),
        "l1_cache_mb": 0,
        "fastokens_bpe_threads_policy": args.fastokens_bpe_threads,
        "rounds": args.rounds,
        "warmup_runs": args.warmup_runs,
        "max_samples": args.max_samples,
        "cores": cores_list,
        "lengths": args.lengths,
        "cpu_topology": {"physical_cores": num_phys, "logical_cpus": total_logical},
        "cpu_info": cpu_info,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    summary_path = out_dir / "summary.json"
    rows: List[dict] = []
    completed = set()
    if args.resume and summary_path.is_file():
        rows = json.loads(summary_path.read_text())
        for r in rows:
            completed.add((r["backend"], r["cores"], r["target_tokens"]))
        print(f"[resume:single] Loaded {len(rows)} completed points from {summary_path}", flush=True)

    total_points = len(backends) * len(cores_list) * len(args.lengths)
    done_idx = 0
    for length in args.lengths:
        corpus_path = corpus_dir / f"{length}.jsonl"
        if not corpus_path.is_file():
            raise FileNotFoundError(
                f"Corpus file missing: {corpus_path}\n"
                f"Generate it first via data_prep/prepare_disjoint_corpus.py --lengths {length}"
            )
        for k in cores_list:
            masks, cpu_mode, _ = partition_masks(k, 1, ordered_cores)
            mask = masks[0]
            for backend in backends:
                done_idx += 1
                key = (backend, k, length)
                if key in completed:
                    print(f"[{done_idx:3d}/{total_points}] [skip] single backend={backend} K={k} len={length}", flush=True)
                    continue

                raw_csv = raw_dir / f"{backend}_c{k}_len{length}.csv"
                cmd = wrap_taskset(
                    mask,
                    [
                        args.bin,
                        "--mode", "single",
                        "--backend", backend,
                        "--tokenizer", args.tokenizer,
                        "--corpus", str(corpus_path),
                        "--l1-cache-mb", "0",
                        "--rounds", str(args.rounds),
                        "--warmup-runs", str(args.warmup_runs),
                        "--max-samples", str(args.max_samples),
                        "--out-csv", str(raw_csv),
                    ],
                )
                if args.no_verify_tokens:
                    cmd.append("--no-verify-tokens")
                env = build_base_env(args.fastokens_bpe_threads, k)
                print(
                    f"[{done_idx:3d}/{total_points}] single backend={backend:4s} K={k:3d}({cpu_mode[:4]}) "
                    f"len={fmt_len(length):>4s} max_samples={args.max_samples}",
                    flush=True,
                )
                p = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if p.returncode != 0:
                    raise RuntimeError(f"Single run failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}")
                lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip().startswith("{")]
                if not lines:
                    raise RuntimeError(f"No JSON summary:\n{p.stdout}\n{p.stderr}")
                s = json.loads(lines[-1])
                row = {
                    "backend": backend,
                    "resolved_backend": s["resolved_backend"],
                    "cores": k,
                    "cpu_mode": cpu_mode,
                    "target_tokens": length,
                    "corpus_samples": s["corpus_samples"],
                    "total_requests": s["total_requests"],
                    "mean_ms": s["mean_ms"],
                    "std_ms": s["std_ms"],
                    "min_ms": s["min_ms"],
                    "p50_ms": s["p50_ms"],
                    "p90_ms": s["p90_ms"],
                    "p95_ms": s["p95_ms"],
                    "p99_ms": s["p99_ms"],
                    "max_ms": s["max_ms"],
                    "throughput_req_s": s["throughput_req_s"],
                    "throughput_tok_s": s["throughput_tok_s"],
                    "mask": mask,
                }
                rows.append(row)
                completed.add(key)
                print(
                    f"    -> mean={s['mean_ms']:8.3f}ms (p50={s['p50_ms']:7.3f}ms, p95={s['p95_ms']:7.3f}ms) "
                    f"rate={s['throughput_req_s']:7.2f} req/s ({s['throughput_tok_s']/1e6:5.2f} M tok/s)",
                    flush=True,
                )
                summary_path.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


# ==============================================================================
# TERMINAL SUMMARY PRINTERS
# ==============================================================================
def print_throughput_card(
    backend: str, rows: List[dict], cpu_info: Dict[str, str], num_phys: int, total_logical: int
) -> None:
    if not rows:
        return
    lengths = sorted({r["target_tokens"] for r in rows})
    cores_all = sorted({r["total_cores"] for r in rows})
    workers_all = sorted({r["instances"] for r in rows})
    label = "fastokens" if backend == "fast" else "HF tokenizers"

    print("\n" + "=" * 96)
    print(f" CPU TOKENIZER PEAK THROUGHPUT SUMMARY  [{label}]")
    print(f" CPU: {cpu_info.get('Model name', 'unknown')}  ({num_phys} phys / {total_logical} logical CPUs)")
    print("=" * 96)
    header = (
        f"{'Length':>7} | {'Cores':>10} | {'W':>2} | {'Best Conc':>12} | "
        f"{'Peak req/s':>11} | {'M tok/s':>8} | {'Mean ms':>9} | {'P95 ms':>9}"
    )
    print(header)
    print("-" * len(header))
    for length in lengths:
        for k in cores_all:
            for w in workers_all:
                cands = [r for r in rows if r["target_tokens"] == length and r["total_cores"] == k and r["instances"] == w]
                if not cands:
                    continue
                best = max(cands, key=lambda x: x["measured_req_s"])
                k_tag = f"{k} (SMT)" if best["cpu_mode"] == "smt" else f"{k} (P)"
                c_tag = (
                    f"{fmt_mult(best['conc_level'])} ({best['total_concurrency']})"
                    if best["conc_mode"] == "mult"
                    else str(best["total_concurrency"])
                )
                print(
                    f"{fmt_len(length):>7} | {k_tag:>10} | {w:>2} | {c_tag:>12} | "
                    f"{best['measured_req_s']:>11.1f} | {best['measured_tok_s']/1e6:>8.2f} | "
                    f"{best['mean_encode_ms']:>9.3f} | {best['p95_encode_ms']:>9.3f}"
                )
    print("=" * 96 + "\n")


def print_backend_comparison_card(
    fast_rows: List[dict], hf_rows: List[dict], out_dir: Path
) -> None:
    if not fast_rows or not hf_rows:
        return
    lengths = sorted({r["target_tokens"] for r in fast_rows} & {r["target_tokens"] for r in hf_rows})
    cores_all = sorted({r["total_cores"] for r in fast_rows} & {r["total_cores"] for r in hf_rows})
    workers_all = sorted({r["instances"] for r in fast_rows} & {r["instances"] for r in hf_rows})

    print("=" * 88)
    print(" FASTOKENS vs HF TOKENIZERS PEAK THROUGHPUT COMPARISON")
    print("=" * 88)
    header = f"{'Length':>7} | {'Cores':>10} | {'W':>2} | {'Fast req/s':>12} | {'HF req/s':>12} | {'Speedup':>9}"
    print(header)
    print("-" * len(header))
    md = [
        "# Throughput Comparison: fastokens vs HF tokenizers",
        "",
        "| Length | Cores | W | fastokens Peak (req/s) | HF Peak (req/s) | Speedup (Fast/HF) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for length in lengths:
        for k in cores_all:
            for w in workers_all:
                fc = [r for r in fast_rows if r["target_tokens"] == length and r["total_cores"] == k and r["instances"] == w]
                hc = [r for r in hf_rows if r["target_tokens"] == length and r["total_cores"] == k and r["instances"] == w]
                if not (fc and hc):
                    continue
                fb = max(fc, key=lambda x: x["measured_req_s"])
                hb = max(hc, key=lambda x: x["measured_req_s"])
                sp = fb["measured_req_s"] / hb["measured_req_s"] if hb["measured_req_s"] > 0 else 0.0
                k_tag = f"{k} (SMT)" if fb["cpu_mode"] == "smt" else f"{k} (P)"
                print(
                    f"{fmt_len(length):>7} | {k_tag:>10} | {w:>2} | "
                    f"{fb['measured_req_s']:>12.1f} | {hb['measured_req_s']:>12.1f} | {sp:>8.2f}x"
                )
                md.append(
                    f"| {fmt_len(length)} | {k_tag} | {w} | **{fb['measured_req_s']:.1f}** | "
                    f"{hb['measured_req_s']:.1f} | **{sp:.2f}x** |"
                )
    print("=" * 88 + "\n")
    (out_dir / "throughput_comparison.md").write_text("\n".join(md) + "\n")


def print_single_card(rows: List[dict], cpu_info: Dict[str, str], num_phys: int, total_logical: int) -> None:
    if not rows:
        return
    print("\n" + "=" * 92)
    print(" SINGLE-REQUEST PURE ENCODE LATENCY SUMMARY")
    print(f" CPU: {cpu_info.get('Model name', 'unknown')}  ({num_phys} phys / {total_logical} logical CPUs)")
    print("=" * 92)
    header = (
        f"{'Length':>7} | {'Cores':>10} | {'Backend':>7} | "
        f"{'Mean ms':>10} | {'P50 ms':>10} | {'P95 ms':>10} | {'M tok/s':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda x: (x["target_tokens"], x["cores"], x["backend"])):
        k_tag = f"{r['cores']} (SMT)" if r["cpu_mode"] == "smt" else f"{r['cores']} (P)"
        print(
            f"{fmt_len(r['target_tokens']):>7} | {k_tag:>10} | {r['backend']:>7} | "
            f"{r['mean_ms']:>10.3f} | {r['p50_ms']:>10.3f} | {r['p95_ms']:>10.3f} | "
            f"{r['throughput_tok_s']/1e6:>8.2f}"
        )
    print("=" * 92 + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="sgl-tokenizer-bench: CPU Tokenizer Throughput & Latency Benchmark")
    ap.add_argument("--mode", choices=["throughput", "single", "all"], default="throughput")
    ap.add_argument("--backend", choices=["fast", "hf", "both"], default="fast",
                    help="Tokenizer backend to benchmark: fast (fastokens, default), hf (HuggingFace), or both")
    ap.add_argument("--profile", choices=["capacity", "scaling"], default="capacity",
                    help="Auto core selection when --cores is omitted: capacity (full cores, default) or scaling (multi-core ladder)")
    ap.add_argument("--model-name", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--cores", nargs="+", type=int, default=None,
                    help="CPU core counts to test (default: auto-detected from host topology)")
    ap.add_argument("--no-smt", action="store_true", help="Exclude full-SMT core count when auto-detecting cores")
    ap.add_argument("--workers", nargs="+", type=int, default=[1],
                    help="Independent router process instances W (default: 1)")
    ap.add_argument("--lengths", nargs="+", type=int, default=DEFAULT_LENGTHS,
                    help="Prompt token lengths (default: 4K 32K 64K 128K 256K 1M)")
    ap.add_argument("--conc-mode", choices=["mult", "fixed"], default="mult")
    ap.add_argument("--conc-values", nargs="+", type=float, default=DEFAULT_CONC_VALUES,
                    help="Concurrency multipliers (mult mode, default: 1..6) or total concurrency (fixed mode)")
    ap.add_argument("--use-off-worker", action="store_true", help="Enable sgl-router off_worker::run path")
    ap.add_argument("--fastokens-bpe-threads", default="auto",
                    help="FASTOKENS_BPE_THREADS policy: auto (default), match_cores, or positive int")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--target-duration-s", type=float, default=3.0)
    ap.add_argument("--warmup-runs", type=int, default=1)
    ap.add_argument("--max-samples", type=int, default=32,
                    help="Max measured samples per length for --mode single (0 = all)")
    ap.add_argument("--no-verify-tokens", action="store_true",
                    help="Skip strict token-count equality check against corpus metadata")
    ap.add_argument("--quick", action="store_true", help="Quick smoke preset")
    ap.add_argument("--out", default=DEFAULT_OUT_DIR)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    if not Path(args.bin).is_file():
        raise FileNotFoundError(f"Benchmark binary not found: {args.bin}. Run harness/build.sh first.")
    if not Path(args.tokenizer).is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {args.tokenizer}")

    ordered_cores, cpu_info = discover_topology()
    num_phys = len(ordered_cores)
    total_logical = sum(len(c) for c in ordered_cores)
    include_smt = not args.no_smt

    print(
        f"Host CPU: {cpu_info.get('Model name', 'unknown')} | "
        f"Available: {num_phys} physical / {total_logical} logical CPUs",
        flush=True,
    )

    backends = ["fast", "hf"] if args.backend == "both" else [args.backend]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plot_bench

    # 1. Single-request mode
    if args.mode in ("single", "all"):
        single_cores = args.cores if args.cores else default_cores_single(num_phys, total_logical, args.quick, include_smt)
        single_dir = out_root / "single"
        print(f"\n=== [Mode: single] backends={backends} cores={single_cores} lengths={args.lengths} ===", flush=True)
        single_rows = run_single_mode(args, backends, ordered_cores, cpu_info, single_cores, single_dir)
        plot_bench.generate_all(single_dir, enable_plots=not args.no_plot)
        print_single_card(single_rows, cpu_info, num_phys, total_logical)

    # 2. Throughput mode
    if args.mode in ("throughput", "all"):
        thr_cores = args.cores if args.cores else default_cores_throughput(num_phys, total_logical, args.profile, include_smt)
        results_by_backend: Dict[str, List[dict]] = {}
        for b in backends:
            sub_dir = out_root / f"throughput_{b}"
            print(
                f"\n=== [Mode: throughput] backend={b} cores={thr_cores} workers={args.workers} "
                f"lengths={args.lengths} conc({args.conc_mode})={args.conc_values} ===",
                flush=True,
            )
            rows_b = run_throughput_for_backend(args, b, ordered_cores, cpu_info, thr_cores, sub_dir)
            plot_bench.generate_all(sub_dir, enable_plots=not args.no_plot)
            print_throughput_card(b, rows_b, cpu_info, num_phys, total_logical)
            results_by_backend[b] = rows_b

        if "fast" in results_by_backend and "hf" in results_by_backend:
            print_backend_comparison_card(results_by_backend["fast"], results_by_backend["hf"], out_root)


if __name__ == "__main__":
    main()
