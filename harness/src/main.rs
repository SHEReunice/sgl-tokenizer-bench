#![allow(dead_code)]

mod adapter;
mod off_worker;
mod stats;

mod config {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub enum TokenizerBackend {
        #[default]
        Hf,
        Fast,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    pub struct TokenizerConfig {
        pub backend: TokenizerBackend,
        pub l1_cache_mb: usize,
    }
}

use anyhow::{bail, ensure, Context, Result};
use config::{TokenizerBackend, TokenizerConfig};
use dynamo_tokenizers::Tokenizer;
use serde::{Deserialize, Serialize};
use stats::{EncodeBackend, L1State};
use std::cell::Cell;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::task::JoinSet;

#[derive(Deserialize)]
struct Sample {
    id: String,
    #[serde(default)]
    warmup: bool,
    n_tokens: usize,
    text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Single,
    Concurrent,
}

struct Args {
    mode: Mode,
    backend: TokenizerBackend,
    tokenizer_path: String,
    corpus_path: String,
    l1_cache_mb: usize,
    rounds: usize,
    warmup_runs: usize,
    workers: usize,
    concurrency: usize,
    min_requests: usize,
    max_samples: usize,
    target_duration_s: f64,
    seed_offset: usize,
    use_off_worker: bool,
    verify_tokens: bool,
    ready_file: Option<String>,
    barrier_file: Option<String>,
    out_csv: Option<String>,
}

fn parse_args() -> Result<Args> {
    let mut mode = Mode::Single;
    let mut backend = TokenizerBackend::Fast;
    let mut tokenizer_path = String::new();
    let mut corpus_path = String::new();
    let mut l1_cache_mb = 0usize;
    let mut rounds = 2usize;
    let mut warmup_runs = 1usize;
    let mut workers = 1usize;
    let mut concurrency = 1usize;
    let mut min_requests = 0usize;
    let mut max_samples = 0usize;
    let mut target_duration_s = 0.0f64;
    let mut seed_offset = 0usize;
    let mut use_off_worker = false;
    let mut verify_tokens = true;
    let mut ready_file = None;
    let mut barrier_file = None;
    let mut out_csv = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let next = |flag: &str, it: &mut std::iter::Skip<std::env::Args>| -> Result<String> {
            it.next()
                .with_context(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--mode" => {
                mode = match next("--mode", &mut it)?.as_str() {
                    "single" => Mode::Single,
                    "concurrent" => Mode::Concurrent,
                    other => bail!("invalid --mode: {other} (expected single|concurrent)"),
                };
            }
            "--backend" => {
                backend = match next("--backend", &mut it)?.as_str() {
                    "hf" => TokenizerBackend::Hf,
                    "fast" => TokenizerBackend::Fast,
                    other => bail!("invalid --backend: {other} (expected hf|fast)"),
                };
            }
            "--tokenizer" => tokenizer_path = next("--tokenizer", &mut it)?,
            "--corpus" => corpus_path = next("--corpus", &mut it)?,
            "--l1-cache-mb" => l1_cache_mb = next("--l1-cache-mb", &mut it)?.parse()?,
            "--rounds" => rounds = next("--rounds", &mut it)?.parse()?,
            "--warmup-runs" => warmup_runs = next("--warmup-runs", &mut it)?.parse()?,
            "--workers" => workers = next("--workers", &mut it)?.parse()?,
            "--concurrency" => concurrency = next("--concurrency", &mut it)?.parse()?,
            "--min-requests" => min_requests = next("--min-requests", &mut it)?.parse()?,
            "--max-samples" => max_samples = next("--max-samples", &mut it)?.parse()?,
            "--target-duration-s" => {
                target_duration_s = next("--target-duration-s", &mut it)?.parse()?
            }
            "--seed-offset" => seed_offset = next("--seed-offset", &mut it)?.parse()?,
            "--use-off-worker" => use_off_worker = true,
            "--no-verify-tokens" => verify_tokens = false,
            "--ready-file" => ready_file = Some(next("--ready-file", &mut it)?),
            "--barrier-file" => barrier_file = Some(next("--barrier-file", &mut it)?),
            "--out-csv" => out_csv = Some(next("--out-csv", &mut it)?),
            other => bail!("unknown argument: {other}"),
        }
    }

    ensure!(!tokenizer_path.is_empty(), "--tokenizer is required");
    ensure!(!corpus_path.is_empty(), "--corpus is required");
    ensure!(rounds > 0, "--rounds must be > 0");
    if mode == Mode::Concurrent {
        ensure!(workers > 0, "--workers must be > 0");
        ensure!(concurrency > 0, "--concurrency must be > 0");
    }

    Ok(Args {
        mode,
        backend,
        tokenizer_path,
        corpus_path,
        l1_cache_mb,
        rounds,
        warmup_runs,
        workers,
        concurrency,
        min_requests,
        max_samples,
        target_duration_s,
        seed_offset,
        use_off_worker,
        verify_tokens,
        ready_file,
        barrier_file,
        out_csv,
    })
}

fn load_corpus(path: &str, max_samples: usize) -> Result<(Vec<Sample>, Vec<Sample>)> {
    let file = File::open(path).with_context(|| format!("open corpus {path}"))?;
    let reader = BufReader::new(file);
    let mut warmups = Vec::new();
    let mut measured = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.with_context(|| format!("read line {} of {path}", idx + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let sample: Sample = serde_json::from_str(&line)
            .with_context(|| format!("parse JSON line {} of {path}", idx + 1))?;
        if sample.warmup {
            warmups.push(sample);
        } else if max_samples == 0 || measured.len() < max_samples {
            measured.push(sample);
        }
        if max_samples > 0 && !warmups.is_empty() && measured.len() >= max_samples {
            break;
        }
    }
    ensure!(
        !measured.is_empty(),
        "corpus has no measured (warmup=false) samples"
    );
    Ok((warmups, measured))
}

#[derive(Serialize)]
struct Summary {
    mode: String,
    requested_backend: String,
    resolved_backend: String,
    l1_state: String,
    l1_cache_mb: usize,
    use_off_worker: bool,
    workers: usize,
    concurrency: usize,
    rounds: usize,
    warmup_runs: usize,
    corpus_samples: usize,
    total_requests: usize,
    target_tokens: usize,
    start_epoch_s: f64,
    end_epoch_s: f64,
    wall_s: f64,
    mean_ms: f64,
    std_ms: f64,
    min_ms: f64,
    p50_ms: f64,
    p90_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    mean_queue_wait_ms: f64,
    p95_queue_wait_ms: f64,
    throughput_req_s: f64,
    throughput_tok_s: f64,
    theoretical_1req_s: f64,
    fastokens_bpe_threads: Option<String>,
    rayon_num_threads: Option<String>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn unix_now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn wait_barrier(ready_file: Option<&str>, barrier_file: Option<&str>) -> Result<()> {
    if let Some(rf) = ready_file {
        std::fs::write(rf, "ready\n").with_context(|| format!("write ready file {rf}"))?;
    }
    if let Some(bf) = barrier_file {
        let path = Path::new(bf);
        while !path.exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn summarize(
    args: &Args,
    resolved_backend: EncodeBackend,
    l1_state: L1State,
    corpus_samples: usize,
    target_tokens: usize,
    start_epoch_s: f64,
    end_epoch_s: f64,
    wall_s: f64,
    encode_ms: &[f64],
    queue_wait_ms: &[f64],
) -> Summary {
    let n = encode_ms.len();
    let mean_ms = encode_ms.iter().sum::<f64>() / (n as f64);
    let var = encode_ms
        .iter()
        .map(|&v| {
            let d = v - mean_ms;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let std_ms = var.sqrt();
    let mut sorted = encode_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let mean_q = queue_wait_ms.iter().sum::<f64>() / (queue_wait_ms.len().max(1) as f64);
    let mut sorted_q = queue_wait_ms.to_vec();
    sorted_q.sort_by(|a, b| a.total_cmp(b));

    let throughput_req_s = (n as f64) / wall_s;
    let throughput_tok_s = ((n * target_tokens) as f64) / wall_s;
    let theoretical_1req_s = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };

    Summary {
        mode: match args.mode {
            Mode::Single => "single".to_string(),
            Mode::Concurrent => "concurrent".to_string(),
        },
        requested_backend: match args.backend {
            TokenizerBackend::Hf => "hf".to_string(),
            TokenizerBackend::Fast => "fast".to_string(),
        },
        resolved_backend: resolved_backend.as_str().to_string(),
        l1_state: l1_state.as_str().to_string(),
        l1_cache_mb: args.l1_cache_mb,
        use_off_worker: args.use_off_worker,
        workers: args.workers,
        concurrency: args.concurrency,
        rounds: args.rounds,
        warmup_runs: args.warmup_runs,
        corpus_samples,
        total_requests: n,
        target_tokens,
        start_epoch_s,
        end_epoch_s,
        wall_s,
        mean_ms,
        std_ms,
        min_ms: sorted[0],
        p50_ms: percentile(&sorted, 0.50),
        p90_ms: percentile(&sorted, 0.90),
        p95_ms: percentile(&sorted, 0.95),
        p99_ms: percentile(&sorted, 0.99),
        max_ms: *sorted.last().unwrap(),
        mean_queue_wait_ms: mean_q,
        p95_queue_wait_ms: percentile(&sorted_q, 0.95),
        throughput_req_s,
        throughput_tok_s,
        theoretical_1req_s,
        fastokens_bpe_threads: std::env::var("FASTOKENS_BPE_THREADS").ok(),
        rayon_num_threads: std::env::var("RAYON_NUM_THREADS").ok(),
    }
}

fn coprime_step(n: usize) -> usize {
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }
    if n <= 2 {
        return 1;
    }
    let mut step = (n / 3).max(1);
    while gcd(step, n) != 1 {
        step += 1;
    }
    step
}

thread_local! {
    static LAST_SAMPLE_IDX: Cell<Option<usize>> = const { Cell::new(None) };
}

fn run_single(
    args: &Args,
    tokenizer: &Arc<Tokenizer>,
    warmups: &[Sample],
    measured: &[Sample],
    mut csv: Option<BufWriter<File>>,
) -> Result<(f64, f64, f64, Vec<f64>, Vec<f64>)> {
    for _ in 0..args.warmup_runs {
        for s in warmups {
            let ids = adapter::encode(tokenizer, &s.text)?;
            if args.verify_tokens {
                ensure!(
                    ids.len() == s.n_tokens,
                    "warmup sample {} expected {} tokens, got {}",
                    s.id,
                    s.n_tokens,
                    ids.len()
                );
            }
        }
    }

    if let Some(ref mut w) = csv {
        writeln!(
            w,
            "round,seq,sample_idx,sample_id,text_bytes,expected_tokens,actual_tokens,queue_wait_ms,encode_ms"
        )?;
    }

    let n = measured.len();
    let step = coprime_step(n);
    let mut encode_ms = Vec::with_capacity(n * args.rounds);
    let mut queue_ms = Vec::with_capacity(n * args.rounds);

    wait_barrier(args.ready_file.as_deref(), args.barrier_file.as_deref())?;
    let start_epoch_s = unix_now_s();
    let wall_start = Instant::now();
    for round in 0..args.rounds {
        let offset = (args.seed_offset + round * 7) % n;
        for seq in 0..n {
            let idx = (offset + seq * step) % n;
            let sample = &measured[idx];
            let t0 = Instant::now();
            let ids = adapter::encode(tokenizer, &sample.text)?;
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if args.verify_tokens {
                ensure!(
                    ids.len() == sample.n_tokens,
                    "sample {} expected {} tokens, got {}",
                    sample.id,
                    sample.n_tokens,
                    ids.len()
                );
            }
            encode_ms.push(dt_ms);
            queue_ms.push(0.0);
            if let Some(ref mut w) = csv {
                writeln!(
                    w,
                    "{},{},{},{},{},{},{},0.000000,{:.6}",
                    round,
                    seq,
                    idx,
                    sample.id,
                    sample.text.len(),
                    sample.n_tokens,
                    ids.len(),
                    dt_ms
                )?;
            }
        }
    }
    let wall_s = wall_start.elapsed().as_secs_f64();
    let end_epoch_s = unix_now_s();
    if let Some(ref mut w) = csv {
        w.flush()?;
    }
    Ok((start_epoch_s, end_epoch_s, wall_s, encode_ms, queue_ms))
}

fn run_concurrent(
    args: &Args,
    tokenizer: &Arc<Tokenizer>,
    warmups: &[Sample],
    measured: Vec<Sample>,
    mut csv: Option<BufWriter<File>>,
) -> Result<(f64, f64, f64, Vec<f64>, Vec<f64>)> {
    // 1) 创建包含 args.workers 个工作线程的 Tokio 运行时
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.workers)
        .enable_all()
        .build()
        .context("build tokio runtime")?;

    let measured = Arc::new(measured);
    let warmups = Arc::new(
        warmups
            .iter()
            .map(|s| (s.id.clone(), s.n_tokens, s.text.clone()))
            .collect::<Vec<_>>(),
    );
    let tok = Arc::clone(tokenizer);
    let use_off_worker = args.use_off_worker;
    let verify_tokens = args.verify_tokens;
    let ready_file = args.ready_file.clone();
    let barrier_file = args.barrier_file.clone();
    let seed_offset = args.seed_offset;
    let target_duration_s = args.target_duration_s;

    let (start_epoch_s, end_epoch_s, wall_s, records) = rt.block_on(async move {
        if args.warmup_runs > 0 && !warmups.is_empty() {
            let mut wjobs = JoinSet::new();
            let total_w = (args.workers * args.warmup_runs).max(warmups.len());
            for i in 0..total_w {
                let tok = Arc::clone(&tok);
                let warmups = Arc::clone(&warmups);
                let idx = i % warmups.len();
                wjobs.spawn(async move {
                    let (ref id, n_tokens, ref text) = warmups[idx];
                    let ids = if use_off_worker {
                        off_worker::run(|| adapter::encode(&tok, text))?
                    } else {
                        adapter::encode(&tok, text)?
                    };
                    if verify_tokens {
                        ensure!(
                            ids.len() == n_tokens,
                            "warmup sample {id} expected {n_tokens} tokens, got {}",
                            ids.len()
                        );
                    }
                    Ok::<_, anyhow::Error>(())
                });
            }
            while let Some(res) = wjobs.join_next().await {
                res??;
            }
        }

        let n = measured.len();
        let step = coprime_step(n);
        let active = args.workers.min(args.concurrency);
        let default_count = match measured[0].n_tokens {
            0..=4096 => 256usize.max(16 * active),
            4097..=32768 => 96usize.max(10 * active),
            32769..=262144 => 32usize.max(6 * active),
            _ => 16usize.max(4 * active),
        };
        let per_round = default_count.max(args.min_requests).max(2 * args.concurrency);

        wait_barrier(ready_file.as_deref(), barrier_file.as_deref())?;
        let start_epoch_s = unix_now_s();
        let mut all_records = Vec::with_capacity(per_round * args.rounds);
        let mut total_wall_s = 0.0f64;
        let min_dur = target_duration_s / (args.rounds as f64);

        for round in 0..args.rounds {
            let mut jobs = JoinSet::new();
            let mut submitted = 0usize;
            let offset = (seed_offset + round * 11) % n;
            let round_start = Instant::now();

            loop {
                // 2) 滑动窗口主循环：始终维持在途任务数 == args.concurrency
                while jobs.len() < args.concurrency
                    && (submitted < per_round
                        || (min_dur > 0.0 && round_start.elapsed().as_secs_f64() < min_dur))
                {
                    let base_idx = (offset + submitted * step) % n;
                    let seq = submitted;
                    let tok = Arc::clone(&tok);
                    let measured = Arc::clone(&measured);
                    let submit = Instant::now(); // <--【时间戳 1：任务提交进 Tokio 队列】
                    jobs.spawn(async move {
                        let idx = LAST_SAMPLE_IDX.with(|cell| {
                            let prev = cell.get();
                            let chosen = if prev == Some(base_idx) && measured.len() > 1 {
                                (base_idx + 1) % measured.len()
                            } else {
                                base_idx
                            };
                            cell.set(Some(chosen));
                            chosen
                        });
                        let sample = &measured[idx];
                        let begin = Instant::now(); // <--【时间戳 2：worker 领到任务，即将开始 encode】
                        let ids = if use_off_worker {
                            off_worker::run(|| adapter::encode(&tok, &sample.text))?
                        } else {
                            adapter::encode(&tok, &sample.text)?
                        };
                        let end = Instant::now(); // <--【时间戳 3：encode 返回】
                        // 排队耗时 = begin - submit
                        // 纯编码耗时 = end - begin
                        if verify_tokens {
                            ensure!(
                                ids.len() == sample.n_tokens,
                                "sample {} expected {} tokens, got {}",
                                sample.id,
                                sample.n_tokens,
                                ids.len()
                            );
                        }
                        Ok::<_, anyhow::Error>((
                            round,
                            seq,
                            idx,
                            sample.id.clone(),
                            sample.text.len(),
                            sample.n_tokens,
                            ids.len(),
                            begin.duration_since(submit).as_secs_f64() * 1000.0,
                            end.duration_since(begin).as_secs_f64() * 1000.0,
                        ))
                    });
                    submitted += 1;
                }
                 // 等任意 1 个在途任务完成，收割结果后，回到上面的 while 立刻再补 1 个新任务进来
                match jobs.join_next().await {
                    Some(res) => all_records.push(res??),
                    None => break,
                }
            }
            total_wall_s += round_start.elapsed().as_secs_f64();
        }
        let end_epoch_s = unix_now_s();
        Ok::<_, anyhow::Error>((start_epoch_s, end_epoch_s, total_wall_s, all_records))
    })?;

    if let Some(ref mut w) = csv {
        writeln!(
            w,
            "round,seq,sample_idx,sample_id,text_bytes,expected_tokens,actual_tokens,queue_wait_ms,encode_ms"
        )?;
        for r in &records {
            writeln!(
                w,
                "{},{},{},{},{},{},{},{:.6},{:.6}",
                r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8
            )?;
        }
        w.flush()?;
    }

    let queue_ms = records.iter().map(|r| r.7).collect();
    let encode_ms = records.iter().map(|r| r.8).collect();
    Ok((start_epoch_s, end_epoch_s, wall_s, encode_ms, queue_ms))
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let cfg = TokenizerConfig {
        backend: args.backend,
        l1_cache_mb: args.l1_cache_mb,
    };

    let (tokenizer, stats) = adapter::load_with(&args.tokenizer_path, cfg)?;
    let resolved = stats.backend();
    let l1_state = stats.l1_state();

    match args.backend {
        TokenizerBackend::Hf => ensure!(
            resolved == EncodeBackend::Hf,
            "requested hf backend, but resolved to {}",
            resolved.as_str()
        ),
        TokenizerBackend::Fast => ensure!(
            matches!(resolved, EncodeBackend::Fast | EncodeBackend::FastTiktoken),
            "requested fast backend, but resolved to {} (fallback rejected)",
            resolved.as_str()
        ),
    }
    if args.l1_cache_mb == 0 {
        ensure!(
            l1_state == L1State::Off,
            "expected L1 cache off, got {}",
            l1_state.as_str()
        );
    }

    let (warmups, measured) = load_corpus(&args.corpus_path, args.max_samples)?;
    let target_tokens = measured[0].n_tokens;
    let corpus_samples = measured.len();

    let csv = match &args.out_csv {
        Some(path) => Some(BufWriter::new(
            File::create(path).with_context(|| format!("create csv {path}"))?,
        )),
        None => None,
    };

    let (start_epoch_s, end_epoch_s, wall_s, encode_ms, queue_ms) = match args.mode {
        Mode::Single => run_single(&args, &tokenizer, &warmups, &measured, csv)?,
        Mode::Concurrent => run_concurrent(&args, &tokenizer, &warmups, measured, csv)?,
    };

    let summary = summarize(
        &args,
        resolved,
        l1_state,
        corpus_samples,
        target_tokens,
        start_epoch_s,
        end_epoch_s,
        wall_s,
        &encode_ms,
        &queue_ms,
    );
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}
