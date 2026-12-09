#![allow(dead_code)]

mod adapter;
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
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct SourceDoc {
    #[serde(rename = "_id")]
    id: String,
    context: String,
}

#[derive(Deserialize)]
struct DisjointDoc {
    #[serde(default)]
    id: String,
    #[serde(default)]
    domain: String,
    text: String,
}

#[derive(Serialize, Clone)]
struct CorpusRow {
    id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    domain: String,
    warmup: bool,
    #[serde(default)]
    rotated: bool,
    n_tokens: usize,
    text_bytes: usize,
    text: String,
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn fnv1a_prefix(s: &str, max_bytes: usize) -> u64 {
    let end = floor_char_boundary(s, max_bytes);
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s[..end].as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn rotate_at_newline(text: &str, frac_num: usize, frac_den: usize) -> String {
    let target = (text.len() * frac_num) / frac_den;
    let target = floor_char_boundary(text, target.clamp(1, text.len().saturating_sub(1)));
    let split = text[target..]
        .find('\n')
        .map(|off| target + off + 1)
        .filter(|&pos| pos < text.len())
        .unwrap_or(target);
    let mut out = String::with_capacity(text.len() + 1);
    out.push_str(&text[split..]);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&text[..split]);
    out
}

fn token_prefix(context: &str, target_len: usize, tok: &Tokenizer) -> Result<Option<(String, usize)>> {
    let minimum = (99 * target_len + 99) / 100;
    let mut hi = floor_char_boundary(context, target_len.saturating_mul(4));
    while hi > 0 {
        let ids = adapter::encode(tok, &context[..hi])?;
        if (minimum..=target_len).contains(&ids.len()) {
            return Ok(Some((context[..hi].to_string(), ids.len())));
        }
        if ids.len() > target_len {
            break;
        }
        if hi == context.len() {
            return Ok(None);
        }
        hi = floor_char_boundary(context, hi.saturating_mul(2));
    }
    let mut lo = 1usize;
    while lo <= hi {
        let mid_raw = lo + (hi - lo) / 2;
        let mid = floor_char_boundary(context, mid_raw);
        if mid == 0 {
            lo = mid_raw + 1;
            continue;
        }
        let ids = adapter::encode(tok, &context[..mid])?;
        if (minimum..=target_len).contains(&ids.len()) {
            return Ok(Some((context[..mid].to_string(), ids.len())));
        }
        if ids.len() > target_len {
            hi = mid.saturating_sub(1);
        } else {
            lo = mid_raw + 1;
        }
    }
    Ok(None)
}

/// Fast proportional-bracket + binary-search exact cut in `[99%, 100%]` of `target_len`.
fn find_exact_cut(
    slice: &str,
    target_len: usize,
    running_bpt: f64,
    tok: &Tokenizer,
) -> Result<Option<(usize, usize)>> {
    if slice.is_empty() {
        return Ok(None);
    }
    let minimum = (99 * target_len + 99) / 100;
    let est = floor_char_boundary(
        slice,
        ((target_len as f64) * running_bpt * 0.996).round().max(1.0) as usize,
    )
    .max(1)
    .min(slice.len());

    let mut n = adapter::encode(tok, &slice[..est])?.len();
    if (minimum..=target_len).contains(&n) {
        return Ok(Some((est, n)));
    }

    let (mut lo, mut hi) = if n < minimum {
        if est == slice.len() {
            return Ok(None);
        }
        let mut cur_lo = est;
        let mut cur_n = n;
        let mut cur_hi = slice.len();
        loop {
            let scale = (target_len as f64 / cur_n.max(1) as f64) * 1.03;
            let cand = floor_char_boundary(slice, ((cur_lo as f64) * scale).ceil() as usize)
                .max(floor_char_boundary(slice, cur_lo.saturating_add(16)))
                .min(slice.len());
            let next_est = if cand <= cur_lo { slice.len() } else { cand };
            let next_n = adapter::encode(tok, &slice[..next_est])?.len();
            if (minimum..=target_len).contains(&next_n) {
                return Ok(Some((next_est, next_n)));
            }
            if next_n > target_len {
                cur_hi = next_est;
                break;
            }
            if next_est == slice.len() {
                return Ok(None);
            }
            cur_lo = next_est;
            cur_n = next_n;
        }
        (cur_lo, cur_hi)
    } else {
        let mut cur_hi = est;
        let mut cur_n = n;
        let mut cur_lo = 1usize;
        loop {
            let scale = (target_len as f64 / cur_n.max(1) as f64) * 0.97;
            let next_est = floor_char_boundary(
                slice,
                ((cur_hi as f64) * scale).floor().max(1.0) as usize,
            )
            .min(cur_hi.saturating_sub(1));
            if next_est == 0 {
                cur_lo = 1;
                break;
            }
            let next_n = adapter::encode(tok, &slice[..next_est])?.len();
            if (minimum..=target_len).contains(&next_n) {
                return Ok(Some((next_est, next_n)));
            }
            if next_n < minimum {
                cur_lo = next_est;
                break;
            }
            cur_hi = next_est;
            cur_n = next_n;
        }
        (cur_lo, cur_hi)
    };

    while lo <= hi {
        let mid_raw = lo + (hi - lo) / 2;
        let mid = floor_char_boundary(slice, mid_raw);
        if mid == 0 {
            lo = mid_raw + 1;
            continue;
        }
        n = adapter::encode(tok, &slice[..mid])?.len();
        if (minimum..=target_len).contains(&n) {
            return Ok(Some((mid, n)));
        }
        if n > target_len {
            if mid == 0 {
                break;
            }
            hi = mid.saturating_sub(1);
        } else {
            lo = mid_raw + 1;
        }
    }
    Ok(None)
}

fn run_pack_disjoint(
    source: &Path,
    out_file: &Path,
    target_len: usize,
    max_samples: usize,
    default_domain: &str,
    tok: &Tokenizer,
) -> Result<()> {
    ensure!(target_len > 0, "--target-len must be > 0");
    if let Some(parent) = out_file.parent() {
        fs::create_dir_all(parent)?;
    }
    let f = File::open(source).with_context(|| format!("open {}", source.display()))?;
    let reader = BufReader::with_capacity(4 * 1024 * 1024, f);
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_file)?);

    let mut buf = String::with_capacity(target_len.saturating_mul(6).min(32 * 1024 * 1024));
    let mut pos: usize = 0;
    let mut running_bpt: f64 = 3.5;
    let mut emitted: usize = 0;
    let mut total_tokens: usize = 0;
    let mut total_bytes: usize = 0;
    let mut docs_consumed: usize = 0;
    let mut domain_label = default_domain.to_string();

    let flush_cuts = |buf: &mut String,
                      pos: &mut usize,
                      running_bpt: &mut f64,
                      emitted: &mut usize,
                      total_tokens: &mut usize,
                      total_bytes: &mut usize,
                      domain_label: &str,
                      writer: &mut BufWriter<File>,
                      eof: bool|
     -> Result<bool> {
        loop {
            if max_samples > 0 && *emitted >= max_samples {
                return Ok(true);
            }
            let avail = buf.len().saturating_sub(*pos);
            let min_trigger = if eof {
                1usize
            } else {
                ((target_len as f64) * (*running_bpt) * 1.06) as usize
            };
            if avail < min_trigger {
                break;
            }
            let slice = &buf[*pos..];
            match find_exact_cut(slice, target_len, *running_bpt, tok)? {
                Some((cut_bytes, n_tok)) => {
                    let row = CorpusRow {
                        id: format!("{domain_label}_{:06}", *emitted),
                        domain: domain_label.to_string(),
                        warmup: false,
                        rotated: false,
                        n_tokens: n_tok,
                        text_bytes: cut_bytes,
                        text: slice[..cut_bytes].to_string(),
                    };
                    serde_json::to_writer(&mut *writer, &row)?;
                    writer.write_all(b"\n")?;
                    *emitted += 1;
                    *total_tokens += n_tok;
                    *total_bytes += cut_bytes;
                    let obs_bpt = (cut_bytes as f64) / (n_tok.max(1) as f64);
                    *running_bpt = (*running_bpt) * 0.75 + obs_bpt * 0.25;
                    *pos += cut_bytes;
                    while *pos < buf.len() && buf.as_bytes()[*pos] == b'\n' {
                        *pos += 1;
                    }
                    if *pos >= 4 * 1024 * 1024 || (*pos > 0 && *pos * 2 >= buf.len()) {
                        buf.drain(..*pos);
                        *pos = 0;
                    }
                }
                None => break,
            }
        }
        Ok(false)
    };

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let doc: DisjointDoc = serde_json::from_str(trimmed)?;
        if doc.text.is_empty() {
            continue;
        }
        if domain_label.is_empty() && !doc.domain.is_empty() {
            domain_label = doc.domain;
        }
        if buf.len() > pos {
            buf.push_str("\n\n");
        }
        buf.push_str(&doc.text);
        docs_consumed += 1;

        let done = flush_cuts(
            &mut buf,
            &mut pos,
            &mut running_bpt,
            &mut emitted,
            &mut total_tokens,
            &mut total_bytes,
            &domain_label,
            &mut writer,
            false,
        )?;
        if done {
            break;
        }
    }

    if max_samples == 0 || emitted < max_samples {
        let _ = flush_cuts(
            &mut buf,
            &mut pos,
            &mut running_bpt,
            &mut emitted,
            &mut total_tokens,
            &mut total_bytes,
            &domain_label,
            &mut writer,
            true,
        )?;
    }

    writer.flush()?;
    let summary = serde_json::json!({
        "domain": domain_label,
        "target_len": target_len,
        "docs_consumed": docs_consumed,
        "emitted": emitted,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "avg_bytes_per_token": if total_tokens > 0 { total_bytes as f64 / total_tokens as f64 } else { 0.0 },
        "out_file": out_file.display().to_string(),
    });
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}

fn main() -> Result<()> {
    let mut source = PathBuf::new();
    let mut tokenizer_path = String::new();
    let mut out_dir = PathBuf::new();
    let mut lengths: Vec<usize> = Vec::new();
    let mut samples = 32usize;
    let mut expand_to = 0usize;
    let mut seed = 42u64;
    let mut verify_hf = true;
    let mut pack_disjoint = false;
    let mut target_len = 0usize;
    let mut max_samples = 0usize;
    let mut domain_label = String::new();

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let next = |flag: &str, it: &mut std::iter::Skip<std::env::Args>| -> Result<String> {
            it.next().with_context(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "--source" => source = PathBuf::from(next("--source", &mut it)?),
            "--tokenizer" => tokenizer_path = next("--tokenizer", &mut it)?,
            "--out" => out_dir = PathBuf::from(next("--out", &mut it)?),
            "--lengths" => {
                let s = next("--lengths", &mut it)?;
                lengths = s
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|p| !p.is_empty())
                    .map(|p| p.parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()?;
            }
            "--samples" => samples = next("--samples", &mut it)?.parse()?,
            "--expand-to" => expand_to = next("--expand-to", &mut it)?.parse()?,
            "--seed" => seed = next("--seed", &mut it)?.parse()?,
            "--no-verify-hf" => verify_hf = false,
            "--pack-disjoint" => pack_disjoint = true,
            "--target-len" => target_len = next("--target-len", &mut it)?.parse()?,
            "--max-samples" => max_samples = next("--max-samples", &mut it)?.parse()?,
            "--domain" => domain_label = next("--domain", &mut it)?,
            other => bail!("unknown argument: {other}"),
        }
    }

    ensure!(!source.as_os_str().is_empty(), "--source is required");
    ensure!(!tokenizer_path.is_empty(), "--tokenizer is required");
    ensure!(!out_dir.as_os_str().is_empty(), "--out is required");

    let (fast_tok, fast_stats) = adapter::load_with(
        &tokenizer_path,
        TokenizerConfig {
            backend: TokenizerBackend::Fast,
            l1_cache_mb: 0,
        },
    )?;
    eprintln!(
        "Loaded prep tokenizer: backend={} l1={}",
        fast_stats.backend().as_str(),
        fast_stats.l1_state().as_str()
    );

    if pack_disjoint {
        return run_pack_disjoint(
            &source,
            &out_dir,
            target_len,
            max_samples,
            &domain_label,
            &fast_tok,
        );
    }

    if lengths.is_empty() {
        lengths = vec![2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
    }

    let hf_tok = if verify_hf {
        let (t, _) = adapter::load_with(
            &tokenizer_path,
            TokenizerConfig {
                backend: TokenizerBackend::Hf,
                l1_cache_mb: 0,
            },
        )?;
        Some(t)
    } else {
        None
    };

    eprintln!("Reading source dataset {} ...", source.display());
    let raw = fs::read_to_string(&source).with_context(|| format!("read {}", source.display()))?;
    let mut docs: Vec<SourceDoc> = if raw.trim_start().starts_with('[') {
        serde_json::from_str(&raw).context("parse JSON array")?
    } else {
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .map(serde_json::from_str)
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("parse JSONL")?
    };
    eprintln!("Loaded {} documents, shuffling with seed={} ...", docs.len(), seed);
    Rng::new(seed).shuffle(&mut docs);

    fs::create_dir_all(&out_dir)?;
    let mut buckets: HashMap<usize, Vec<CorpusRow>> = lengths.iter().map(|&l| (l, Vec::new())).collect();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut mismatch_count = 0usize;

    for doc in &docs {
        let remaining: Vec<usize> = lengths
            .iter()
            .copied()
            .filter(|len| buckets[len].len() < samples + 1)
            .collect();
        if remaining.is_empty() {
            break;
        }
        let ctx = &doc.context;
        if ctx.is_empty() {
            continue;
        }
        let key = fnv1a_prefix(ctx, 2048);
        if !seen.insert(key) {
            continue;
        }

        let largest = *remaining.iter().max().unwrap();
        let mut end = floor_char_boundary(ctx, largest.saturating_mul(4));
        let source_ids = loop {
            let ids = adapter::encode(&fast_tok, &ctx[..end])?;
            if ids.len() >= largest || end == ctx.len() {
                break ids;
            }
            end = floor_char_boundary(ctx, end.saturating_mul(2));
        };

        for &len in &remaining {
            let minimum = (99 * len + 99) / 100;
            if source_ids.len() < minimum {
                continue;
            }

            let prefix_ids = &source_ids[..len.min(source_ids.len())];
            let decoded = adapter::decode_complete(&fast_tok, prefix_ids, false)?;
            let mut text = decoded.trim_end_matches('\u{FFFD}').to_string();
            let mut n_tok = adapter::encode(&fast_tok, &text)?.len();
            if !ctx.starts_with(&text) || !(minimum..=len).contains(&n_tok) {
                match token_prefix(ctx, len, &fast_tok)? {
                    Some((t, n)) => {
                        text = t;
                        n_tok = n;
                    }
                    None => continue,
                }
            }

            if let Some(ref hf) = hf_tok {
                let hf_ids = adapter::encode(hf, &text)?;
                if hf_ids.len() != n_tok {
                    mismatch_count += 1;
                    continue;
                }
            }

            let list = buckets.get_mut(&len).unwrap();
            list.push(CorpusRow {
                id: doc.id.clone(),
                domain: String::new(),
                warmup: list.is_empty(),
                rotated: false,
                n_tokens: n_tok,
                text_bytes: text.len(),
                text,
            });
        }
    }

    let mut summary = serde_json::Map::new();
    for &len in &lengths {
        let list = buckets.get_mut(&len).unwrap();
        let orig_measured = list.len().saturating_sub(1);
        let mut rotated_added = 0usize;

        if expand_to > 0 && orig_measured > 0 && orig_measured < expand_to {
            let base: Vec<CorpusRow> = list[1..].to_vec();
            let mut round_idx = 1usize;
            while list.len().saturating_sub(1) < expand_to {
                for src_row in &base {
                    if list.len().saturating_sub(1) >= expand_to {
                        break;
                    }
                    let den = 7 + (round_idx / 6) * 4;
                    let num = (round_idx % (den - 1)) + 1;
                    let rot_text = rotate_at_newline(&src_row.text, num, den);
                    let n_tok = adapter::encode(&fast_tok, &rot_text)?.len();
                    list.push(CorpusRow {
                        id: format!("{}_rot{}", src_row.id, round_idx),
                        domain: String::new(),
                        warmup: false,
                        rotated: true,
                        n_tokens: n_tok,
                        text_bytes: rot_text.len(),
                        text: rot_text,
                    });
                    rotated_added += 1;
                }
                round_idx += 1;
            }
        }

        let path = out_dir.join(format!("{len}.jsonl"));
        let mut w = BufWriter::new(File::create(&path)?);
        for row in list.iter() {
            serde_json::to_writer(&mut w, row)?;
            w.write_all(b"\n")?;
        }
        w.flush()?;

        summary.insert(
            len.to_string(),
            serde_json::json!({
                "total": list.len(),
                "warmup": usize::from(!list.is_empty()),
                "original_measured": orig_measured,
                "rotated_added": rotated_added,
                "measured": list.len().saturating_sub(1),
            }),
        );
    }

    eprintln!("Done. HF/Fast token-count mismatches skipped: {mismatch_count}");
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
