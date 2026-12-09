#!/usr/bin/env python3
"""Build 3-domain (LongBench-v2 + FineWeb-Edu-Chinese + CodeParrot-Clean)
0%-overlap exact-token-length corpora for sgl-tokenizer-bench.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

try:
    import pyarrow.parquet as pq
except ImportError as exc:
    sys.stderr.write(
        "ERROR: pyarrow is required to read FineWeb-Edu-Chinese parquet files.\n"
        "Install dependencies with: pip install -r requirements.txt\n"
    )
    raise SystemExit(1) from exc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREP_BIN = str(REPO_ROOT / "harness" / "target" / "release" / "sgl-router-corpus-prep")
DEFAULT_TOKENIZER = str(REPO_ROOT / "data" / "tokenizers" / "DeepSeek-V4.1-Flash" / "tokenizer.json")
DEFAULT_RAW_ROOT = str(REPO_ROOT / "raw_corpora")
DEFAULT_OUT_DIR = str(REPO_ROOT / "data" / "corpus")
DEFAULT_LENGTHS = [4096, 32768, 65536, 131072, 262144, 1048576]

# Balanced per-domain sample caps (0 = use all available 0%-overlap tokens)
DEFAULT_CAPS: Dict[int, Dict[str, int]] = {
    4096: {"longbench_v2": 6000, "zh_fineweb": 6000, "code_codeparrot": 6000},
    32768: {"longbench_v2": 3000, "zh_fineweb": 3000, "code_codeparrot": 3000},
    65536: {"longbench_v2": 1500, "zh_fineweb": 1500, "code_codeparrot": 1500},
    131072: {"longbench_v2": 800, "zh_fineweb": 800, "code_codeparrot": 800},
    262144: {"longbench_v2": 0, "zh_fineweb": 0, "code_codeparrot": 570},
    1048576: {"longbench_v2": 0, "zh_fineweb": 0, "code_codeparrot": 145},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def pack_cpu_mask(max_cpus: int = 32) -> List[str]:
    """Use up to max_cpus from current affinity mask (safe inside containers/cgroups)."""
    try:
        avail = sorted(os.sched_getaffinity(0))
        if avail:
            chosen = avail[: min(max_cpus, len(avail))]
            return ["taskset", "-c", format_cpu_list(chosen)]
    except Exception:
        pass
    return []


def extract_longbench_v2(lb2_path: Path, out_jsonl: Path, seed: int) -> dict:
    if not lb2_path.is_file():
        raise FileNotFoundError(
            f"LongBench-v2 data.json not found at {lb2_path}. "
            "Run data_prep/download_raw_corpora.sh first or pass --lb2."
        )
    data = json.loads(lb2_path.read_text(encoding="utf-8"))
    seen = set()
    docs = []
    for i, d in enumerate(data):
        txt = (d.get("context") or "").strip()
        if len(txt) < 200:
            continue
        h = hashlib.sha256(txt.encode("utf-8")).digest()
        if h in seen:
            continue
        seen.add(h)
        docs.append({"id": d.get("_id", f"lb2_{i}"), "domain": "longbench_v2", "text": txt})
    random.Random(seed).shuffle(docs)
    total_bytes = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for doc in docs:
            total_bytes += len(doc["text"].encode("utf-8"))
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return {"raw_docs": len(data), "unique_docs": len(docs), "utf8_bytes": total_bytes}


def extract_zh_fineweb(zh_dir: Path, out_jsonl: Path, seed: int) -> dict:
    files = sorted(glob.glob(str(zh_dir / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {zh_dir}")
    seen = set()
    docs = []
    raw_count = 0
    for fp in files:
        table = pq.read_table(fp, columns=["text"])
        for txt in table["text"].to_pylist():
            raw_count += 1
            if not txt:
                continue
            txt = txt.strip()
            if len(txt) < 200:
                continue
            h = hashlib.sha256(txt.encode("utf-8")).digest()
            if h in seen:
                continue
            seen.add(h)
            docs.append({"id": f"zh_{len(docs):06d}", "domain": "zh_fineweb", "text": txt})
    random.Random(seed + 1).shuffle(docs)
    total_bytes = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for doc in docs:
            total_bytes += len(doc["text"].encode("utf-8"))
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return {"shards": len(files), "raw_docs": raw_count, "unique_docs": len(docs), "utf8_bytes": total_bytes}


def extract_code_codeparrot(code_dir: Path, out_jsonl: Path, seed: int, max_utf8_bytes: int = 700_000_000) -> dict:
    files = sorted(glob.glob(str(code_dir / "*.json.gz")))
    if not files:
        raise FileNotFoundError(f"No .json.gz files found under {code_dir}")
    seen = set()
    docs = []
    raw_count = 0
    total_bytes = 0
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                raw_count += 1
                obj = json.loads(line)
                if obj.get("autogenerated"):
                    continue
                txt = (obj.get("content") or "").strip()
                if len(txt) < 200:
                    continue
                b = txt.encode("utf-8")
                h = hashlib.sha256(b).digest()
                if h in seen:
                    continue
                seen.add(h)
                docs.append({"id": f"code_{len(docs):06d}", "domain": "code_codeparrot", "text": txt})
                total_bytes += len(b)
                if max_utf8_bytes > 0 and total_bytes >= max_utf8_bytes:
                    break
        if max_utf8_bytes > 0 and total_bytes >= max_utf8_bytes:
            break
    random.Random(seed + 2).shuffle(docs)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return {"shards": len(files), "raw_docs": raw_count, "unique_docs": len(docs), "utf8_bytes": total_bytes}


def run_rust_pack(
    prep_bin: str,
    tokenizer: str,
    src_jsonl: Path,
    out_jsonl: Path,
    target_len: int,
    max_samples: int,
    domain: str,
) -> dict:
    cmd = pack_cpu_mask(32) + [
        prep_bin,
        "--pack-disjoint",
        "--source", str(src_jsonl),
        "--tokenizer", tokenizer,
        "--out", str(out_jsonl),
        "--target-len", str(target_len),
        "--max-samples", str(max_samples),
        "--domain", domain,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in reversed(p.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON output from prep:\n{p.stdout}\n{p.stderr}")


def interleave_domain_files(domain_files: dict, out_path: Path) -> dict:
    """Round-robin interleave domain JSONLs, set row 0 as warmup=true, compute exact stats."""
    iters = {dom: fp.open("r", encoding="utf-8") for dom, fp in domain_files.items()}
    domains = list(domain_files.keys())
    active = list(domains)
    per_domain_counts = {d: 0 for d in domains}
    per_domain_bytes = {d: 0 for d in domains}
    per_domain_tokens = {d: 0 for d in domains}
    min_tok = None
    max_tok = 0
    total_rows = 0

    try:
        with out_path.open("w", encoding="utf-8") as out_f:
            while active:
                next_active = []
                for dom in active:
                    line = iters[dom].readline()
                    if not line:
                        continue
                    obj = json.loads(line)
                    obj["warmup"] = (total_rows == 0)
                    out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    nt = int(obj["n_tokens"])
                    nb = int(obj["text_bytes"])
                    per_domain_counts[dom] += 1
                    per_domain_tokens[dom] += nt
                    per_domain_bytes[dom] += nb
                    min_tok = nt if min_tok is None else min(min_tok, nt)
                    max_tok = max(max_tok, nt)
                    total_rows += 1
                    next_active.append(dom)
                active = next_active
    finally:
        for f in iters.values():
            f.close()

    tot_tok = sum(per_domain_tokens.values())
    tot_bytes = sum(per_domain_bytes.values())
    return {
        "total": total_rows,
        "warmup": 1 if total_rows > 0 else 0,
        "measured": max(0, total_rows - 1),
        "rotated_added": 0,
        "overlap_pct": 0.0,
        "min_tokens": min_tok or 0,
        "max_tokens": max_tok,
        "avg_tokens": tot_tok / total_rows if total_rows else 0.0,
        "avg_bytes_per_token": tot_bytes / tot_tok if tot_tok else 0.0,
        "per_domain_counts": per_domain_counts,
        "per_domain_avg_bpt": {
            d: round(per_domain_bytes[d] / per_domain_tokens[d], 3) if per_domain_tokens[d] else 0.0
            for d in domains
        },
        "file": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 3-domain 0%-overlap benchmark corpora")
    ap.add_argument("--prep-bin", default=DEFAULT_PREP_BIN)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    ap.add_argument("--lb2", default=None, help="Path to LongBench-v2 data.json (default: <raw-root>/longbench_v2/data.json)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--lengths", nargs="+", type=int, default=DEFAULT_LENGTHS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true", help="Skip lengths whose <len>.jsonl already exists")
    ap.add_argument("--max-samples-per-domain", type=int, default=0, help="Override per-domain sample cap (0=use defaults)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_root = Path(args.raw_root)
    lb2_path = Path(args.lb2) if args.lb2 else (raw_root / "longbench_v2" / "data.json")

    if not Path(args.prep_bin).is_file():
        raise FileNotFoundError(f"prep binary not found: {args.prep_bin}. Run harness/build.sh first.")
    if not Path(args.tokenizer).is_file():
        raise FileNotFoundError(f"tokenizer not found: {args.tokenizer}")

    todo_lengths = []
    for length in args.lengths:
        fp = out_dir / f"{length}.jsonl"
        if args.skip_existing and fp.is_file() and fp.stat().st_size > 0:
            print(f"[SKIP] {fp} already exists ({fp.stat().st_size / 1e6:.1f} MB)")
        else:
            todo_lengths.append(length)

    if not todo_lengths:
        print("All requested corpus lengths already exist; nothing to build.")
        return

    t0 = time.time()
    manifest_path = out_dir / "manifest.json"
    existing_files = {}
    if manifest_path.is_file():
        try:
            existing_files = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
        except Exception:
            existing_files = {}

    with tempfile.TemporaryDirectory(prefix="sgl_disjoint_") as tmp:
        tmp_dir = Path(tmp)
        print("=== 1. Extracting & SHA-256 deduplicating 3 domains ===")
        lb2_stream = tmp_dir / "stream_longbench_v2.jsonl"
        zh_stream = tmp_dir / "stream_zh_fineweb.jsonl"
        code_stream = tmp_dir / "stream_code_codeparrot.jsonl"

        s_lb2 = extract_longbench_v2(lb2_path, lb2_stream, args.seed)
        print("  longbench_v2   :", s_lb2)
        s_zh = extract_zh_fineweb(raw_root / "zh_fineweb", zh_stream, args.seed)
        print("  zh_fineweb     :", s_zh)
        s_code = extract_code_codeparrot(raw_root / "code_codeparrot", code_stream, args.seed)
        print("  code_codeparrot:", s_code)

        domain_streams = {
            "longbench_v2": lb2_stream,
            "zh_fineweb": zh_stream,
            "code_codeparrot": code_stream,
        }

        manifest = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "pipeline": "3-domain 0%-overlap streaming pack (domain-pure per request, round-robin interleaved)",
            "tokenizer": str(Path(args.tokenizer).resolve()),
            "tokenizer_sha256": sha256_file(Path(args.tokenizer)),
            "length_unit": "tokens",
            "tolerance": "99%-100% of target token length",
            "seed": args.seed,
            "sources": {
                "longbench_v2": {"path": str(lb2_path), "sha256": sha256_file(lb2_path), **s_lb2},
                "zh_fineweb": {"dataset": "opencsg/Fineweb-Edu-Chinese-V2.1 (4_5)", "dir": str(raw_root / "zh_fineweb"), **s_zh},
                "code_codeparrot": {"dataset": "codeparrot/codeparrot-clean", "dir": str(raw_root / "code_codeparrot"), **s_code},
            },
            "files": existing_files,
        }

        print("\n=== 2. Packing 0%-overlap exact-token corpora per length ===")
        for length in todo_lengths:
            t_len = time.time()
            caps = DEFAULT_CAPS.get(length, {"longbench_v2": 0, "zh_fineweb": 0, "code_codeparrot": 0})
            dom_out_files = {}
            for dom, stream_p in domain_streams.items():
                cap = args.max_samples_per_domain if args.max_samples_per_domain > 0 else caps.get(dom, 0)
                dom_out = tmp_dir / f"{dom}_{length}.jsonl"
                res = run_rust_pack(args.prep_bin, args.tokenizer, stream_p, dom_out, length, cap, dom)
                print(
                    f"  len={length:7d} | {dom:16s} | emitted={res['emitted']:6d} | "
                    f"tokens={res['total_tokens']/1e6:6.2f}M | bpt={res['avg_bytes_per_token']:.2f}"
                )
                dom_out_files[dom] = dom_out

            final_path = out_dir / f"{length}.jsonl"
            fstats = interleave_domain_files(dom_out_files, final_path)
            manifest["files"][str(length)] = fstats
            print(
                f"  => {final_path.name}: total={fstats['total']} (measured={fstats['measured']}) | "
                f"domains={fstats['per_domain_counts']} | size={fstats['size_bytes']/1e6:.1f} MB | "
                f"elapsed={time.time()-t_len:.1f}s\n"
            )

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL DONE in {time.time() - t0:.1f}s! Manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
