//! Benchmark command: measures endpoint throughput, latency, reliability, and positional bias.
//!
//! Runs N pairs of judgements, each in both directions (A vs B and B vs A),
//! collecting timing, token usage, verdict distribution, and flip rate statistics.

use crate::args::{BenchmarkArgs, ConfigArgs};
use crate::config;
use crate::{DEFAULT_BENCHMARK_PAIRS, Error};
use crate::llm::{FatalSlot, LlmConfig, LlmError, send_pair_judgement_request};
use crate::probe;
use crate::prompt::build_prompt;
use crate::report::Reporter;
use crate::resolve::{
    resolve_config, resolve_config_with_template, resolve_judges, ResolvedConfig, ResolvedJudge,
};
use nanojudge_core::seed;
use rand::Rng;
use rand::seq::SliceRandom;
use reqwest::Client;
use serde::Deserialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

#[derive(Deserialize)]
struct BenchmarkQuestion {
    question: String,
    target_length: String,
    item1: String,
    item2: String,
}

const BENCHMARK_QUESTIONS: &str = include_str!("benchmark_questions.json");

/// Result of a single benchmark judgement (one direction).
struct SingleResult {
    latency_secs: f64,
    prompt_tokens: u64,
    completion_tokens: u64,
    response_len_chars: usize,
    /// Parsed `[P(Option 1), P(Option 2)]`; `None` on parse failure or request error.
    category_probs: Option<[f64; 2]>,
    request_error: bool,
    prompt_text: String,
    response_text: String,
}

/// Per-judgement latency summary for a benchmark run.
#[derive(Debug, Clone)]
pub struct LatencyStats {
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub min: f64,
    pub max: f64,
}

/// Structured result of benchmarking one judge.
#[derive(Debug, Clone)]
pub struct BenchmarkReport {
    pub display_name: String,
    pub endpoint: String,
    pub model: String,
    pub num_pairs: usize,
    pub total_judgements: usize,
    pub wall_clock_secs: f64,
    pub judgements_per_sec: f64,
    pub successful_count: usize,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub latency: Option<LatencyStats>,
    pub request_errors: usize,
    pub parseable_count: usize,
    pub answered_count: usize,
    pub avg_response_chars: f64,
    pub logprobs: bool,
    /// Sum of `[P(Option 1), P(Option 2)]` across all parseable judgements
    /// (exact integer win counts when logprobs are disabled).
    pub verdict_weights: [f64; 2],
    pub log_filename: Option<String>,
}

/// Print a benchmark report to stdout.
pub fn print_report(report: &BenchmarkReport) {
    let total_tokens = report.total_prompt_tokens + report.total_completion_tokens;
    let has_token_data = total_tokens > 0;
    let verdict_labels = ["Option 1", "Option 2"];
    let total_verdict_weight: f64 = report.verdict_weights.iter().sum();

    println!("── Throughput ──────────────────────────────────");
    println!("Judgements/sec:       {:.2}", report.judgements_per_sec);
    if has_token_data {
        println!("Output tokens/sec:     {:.0}", report.total_completion_tokens as f64 / report.wall_clock_secs);
        println!("Avg input tokens:      {:.0}", report.total_prompt_tokens as f64 / report.successful_count.max(1) as f64);
        println!("Avg output tokens:     {:.0}", report.total_completion_tokens as f64 / report.successful_count.max(1) as f64);
    } else {
        println!("(Token data not available from this endpoint)");
    }

    println!();
    println!("── Latency (per judgement) ────────────────────");
    if let Some(ref latency) = report.latency {
        println!("P50:    {:.2}s", latency.p50);
        println!("P95:    {:.2}s", latency.p95);
        println!("P99:    {:.2}s", latency.p99);
        println!("Min:    {:.2}s    Max: {:.2}s", latency.min, latency.max);
    } else {
        println!("(No successful judgements)");
    }

    println!();
    println!("── Reliability ─────────────────────────────────");
    if report.answered_count > 0 {
        println!(
            "Verdict parse rate:    {:.1}%  ({}/{})",
            report.parseable_count as f64 / report.answered_count as f64 * 100.0,
            report.parseable_count,
            report.answered_count,
        );
    }
    println!(
        "Request error rate:    {:.1}%  ({}/{})",
        report.request_errors as f64 / report.total_judgements as f64 * 100.0,
        report.request_errors,
        report.total_judgements,
    );
    println!("Avg response length:   {:.0} chars", report.avg_response_chars);

    println!();
    println!("── Verdict Distribution ────────────────────────");
    if total_verdict_weight > 0.0 {
        for (i, label) in verdict_labels.iter().enumerate() {
            let pct = report.verdict_weights[i] / total_verdict_weight * 100.0;
            if report.logprobs {
                println!("{}: {:>5.1}%  ({:.1})", label, pct, report.verdict_weights[i]);
            } else {
                println!("{}: {:>5.1}%  ({:.0})", label, pct, report.verdict_weights[i]);
            }
        }
    } else {
        println!("(No parseable verdicts)");
    }

    println!();
    println!("── Positional Bias ─────────────────────────────");
    if total_verdict_weight > 0.0 {
        println!(
            "Option 1 win rate:     {:.1}%",
            report.verdict_weights[0] / total_verdict_weight * 100.0,
        );
    } else {
        println!("(Insufficient data for positional bias)");
    }

    if has_token_data {
        println!();
        println!("── Cost Estimate ───────────────────────────────");
        println!(
            "Tokens used:           {:>7}  ({} in + {} out)",
            total_tokens, report.total_prompt_tokens, report.total_completion_tokens,
        );
        if report.successful_count > 1 {
            let tokens_per_judgement = total_tokens as f64 / report.successful_count as f64;
            println!("At this rate, 1000 judgements ≈ {:.0}K tokens", tokens_per_judgement * 1000.0 / 1000.0);
        }
    }

    if let Some(ref log_filename) = report.log_filename {
        println!();
        println!("Detailed log written to: {log_filename}");
    }
}

/// Programmatic inputs for running the benchmark without CLI args or a config file.
pub struct BenchmarkRequest {
    pub config: config::NanojudgeConfig,
    /// Fallback bearer token for judges without `api_key` or `api_key_env`
    /// (falls back to `OPENAI_API_KEY` if unset).
    pub api_key: Option<String>,
    /// Optional raw prompt template string; overrides `config.prompt_template`
    /// without reading from disk.
    pub prompt_template: Option<String>,
    /// Number of judgement pairs to run (each pair runs both directions).
    pub num_pairs: usize,
    /// Skip endpoint probing before running the benchmark.
    pub skip_probe: bool,
    /// Optional directory to write detailed `benchmark_<judge>_<timestamp>.log`
    /// files into. Defaults to `None` (no log file written).
    pub log_dir: Option<PathBuf>,
    /// Optional JSONL file used to cache and record endpoint probes when
    /// `skip_probe` is `false` (pass `Some(probe::probes_path()?)` for the CLI
    /// default location). Defaults to `None` (each call probes judges fresh in
    /// memory with no disk reads or writes; pass a cache path or set
    /// `skip_probe: true` to avoid re-probing across calls).
    pub probe_records_path: Option<PathBuf>,
}

impl Default for BenchmarkRequest {
    fn default() -> Self {
        Self {
            config: config::NanojudgeConfig::default(),
            api_key: None,
            prompt_template: None,
            num_pairs: DEFAULT_BENCHMARK_PAIRS,
            skip_probe: false,
            log_dir: None,
            probe_records_path: None,
        }
    }
}

/// Entrypoint for the `benchmark` command.
pub async fn run(args: BenchmarkArgs, reporter: Arc<dyn Reporter>) -> crate::Result<Vec<BenchmarkReport>> {
    run_with(args, reporter, |_| {}).await
}

/// Run the `benchmark` command, invoking `on_report` as each judge finishes.
pub async fn run_with(
    args: BenchmarkArgs,
    reporter: Arc<dyn Reporter>,
    on_report: impl FnMut(&BenchmarkReport),
) -> crate::Result<Vec<BenchmarkReport>> {
    let (config_path, cfg) = config::load_config(args.config.as_deref())?;
    let resolved = resolve_config(&args.cfg, &cfg, reporter.as_ref())?;
    if resolved.lineup_size != 2 {
        return Err(Error::Config(format!(
            "benchmark only runs pairwise comparisons (got lineup_size = {}). Pass --lineup-size 2 to override.",
            resolved.lineup_size
        )));
    }
    let judges = resolve_judges(
        &args.cfg,
        &cfg,
        Some(&config_path),
        resolved.deliberation_enabled,
        resolved.lineup_size,
        reporter.as_ref(),
    )?;
    let probe_records_path = if args.skip_probe {
        None
    } else {
        Some(probe::probes_path()?)
    };
    run_resolved(
        &resolved,
        &judges,
        BenchmarkRunOptions {
            num_pairs: args.num_pairs,
            skip_probe: args.skip_probe,
            log_dir: Some(Path::new(".")),
            probe_records_path: probe_records_path.as_deref(),
        },
        reporter,
        on_report,
    )
    .await
}

/// Programmatic equivalent of [`run`].
pub async fn run_request(
    req: BenchmarkRequest,
    reporter: Arc<dyn Reporter>,
) -> crate::Result<Vec<BenchmarkReport>> {
    run_request_with(req, reporter, |_| {}).await
}

/// Programmatic equivalent of [`run_with`], invoking `on_report` as each judge finishes.
pub async fn run_request_with(
    req: BenchmarkRequest,
    reporter: Arc<dyn Reporter>,
    on_report: impl FnMut(&BenchmarkReport),
) -> crate::Result<Vec<BenchmarkReport>> {
    let cli = ConfigArgs {
        api_key: req.api_key,
        ..Default::default()
    };
    let resolved = resolve_config_with_template(
        &cli,
        &req.config,
        req.prompt_template.as_deref(),
        reporter.as_ref(),
    )?;
    if resolved.lineup_size != 2 {
        return Err(Error::Config(format!(
            "benchmark only runs pairwise comparisons (got lineup_size = {}). Set lineup_size = 2.",
            resolved.lineup_size
        )));
    }
    let judges = resolve_judges(
        &cli,
        &req.config,
        None,
        resolved.deliberation_enabled,
        resolved.lineup_size,
        reporter.as_ref(),
    )?;
    run_resolved(
        &resolved,
        &judges,
        BenchmarkRunOptions {
            num_pairs: req.num_pairs,
            skip_probe: req.skip_probe,
            log_dir: req.log_dir.as_deref(),
            probe_records_path: req.probe_records_path.as_deref(),
        },
        reporter,
        on_report,
    )
    .await
}

struct BenchmarkRunOptions<'a> {
    num_pairs: usize,
    skip_probe: bool,
    log_dir: Option<&'a Path>,
    probe_records_path: Option<&'a Path>,
}

async fn run_resolved(
    resolved: &ResolvedConfig,
    judges: &[ResolvedJudge],
    opts: BenchmarkRunOptions<'_>,
    reporter: Arc<dyn Reporter>,
    mut on_report: impl FnMut(&BenchmarkReport),
) -> crate::Result<Vec<BenchmarkReport>> {
    let BenchmarkRunOptions {
        num_pairs,
        skip_probe,
        log_dir,
        probe_records_path,
    } = opts;
    if num_pairs == 0 {
        return Err(Error::Config("num-pairs must be at least 1".into()));
    }
    if let Some(dir) = log_dir
        && !dir.is_dir()
    {
        return Err(Error::Io(format!("Log directory does not exist: {}", dir.display())));
    }

    if !skip_probe {
        probe::check_judges(judges, probe_records_path, reporter.as_ref()).await?;
    }

    let template = &resolved.prompt_template;
    let mut reports = Vec::with_capacity(judges.len());

    for judge in judges {
        let llm_config = LlmConfig {
            endpoint: judge.endpoint.clone(),
            model: judge.model.clone(),
            api_key: judge.api_key.clone(),
            temperature: judge.temperature,
            presence_penalty: judge.presence_penalty,
            top_p: judge.top_p,
            logprobs: judge.logprobs,
            max_tokens: judge.max_tokens,
            reasoning_effort: judge.reasoning_effort.clone(),
            chat_template_kwargs: judge.chat_template_kwargs.clone(),
            provider: judge.provider.clone(),
            request_timeout: judge.request_timeout,
        };

        let report = run_benchmark(
            &llm_config,
            &judge.display_name,
            num_pairs,
            judge.concurrency,
            judge.min_logprob_coverage,
            resolved.deliberation_enabled,
            template,
            resolved.seed,
            log_dir,
            reporter.clone(),
        )
        .await?;
        on_report(&report);
        reports.push(report);

        if judges.len() > 1 {
            reporter.line("");
        }
    }

    Ok(reports)
}

/// Turn a judge display name into a filesystem-safe filename component.
/// Keeps ASCII alphanumerics and `_`, collapses any other run into a single
/// `-`, and trims leading/trailing `-`/`_`. Slugs longer than 150 chars are
/// truncated with an 8-hex-char hash suffix of the full name so arbitrarily
/// long names that share a prefix still stay distinct.
fn sanitize_filename_slug(name: &str) -> String {
    const MAX_LEN: usize = 150;
    const HASH_SUFFIX_LEN: usize = 9; // "-" + 8 hex chars
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches(['-', '_']);
    if trimmed.len() <= MAX_LEN {
        return trimmed.to_string();
    }
    let prefix = trimmed[..MAX_LEN - HASH_SUFFIX_LEN].trim_end_matches(['-', '_']);
    let hash = nanojudge_core::prompt_hash(name) as u32;
    format!("{prefix}-{hash:08x}")
}

/// Create a new benchmark log file in `dir` without ever overwriting an
/// existing file. Includes a sanitized judge slug in the filename and appends
/// `_2`, `_3`, ... if a file with the same name already exists.
fn create_unique_log_file(
    dir: &Path,
    display_name: &str,
    timestamp: &str,
) -> crate::Result<(std::fs::File, PathBuf)> {
    let slug = sanitize_filename_slug(display_name);
    let stem = if slug.is_empty() {
        format!("benchmark_{timestamp}")
    } else {
        format!("benchmark_{slug}_{timestamp}")
    };
    let use_bare = dir == Path::new(".") || dir.as_os_str().is_empty();

    for attempt in 1usize.. {
        let bare_name = if attempt == 1 {
            format!("{stem}.log")
        } else {
            format!("{stem}_{attempt}.log")
        };
        let path = if use_bare {
            PathBuf::from(&bare_name)
        } else {
            dir.join(&bare_name)
        };
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((file, path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Error::Io(format!(
                    "Failed to create log file {}: {e}",
                    path.display()
                )));
            }
        }
    }
    unreachable!("usize attempt loop exhausted")
}

/// Run the benchmark for a single judge.
#[allow(clippy::too_many_arguments)]
async fn run_benchmark(
    llm_config: &LlmConfig,
    display_name: &str,
    num_pairs: usize,
    concurrency: usize,
    min_logprob_coverage: f64,
    deliberation_enabled: bool,
    template: &str,
    run_seed: Option<u64>,
    log_dir: Option<&Path>,
    reporter: Arc<dyn Reporter>,
) -> crate::Result<BenchmarkReport> {
    let questions: Vec<BenchmarkQuestion> = serde_json::from_str(BENCHMARK_QUESTIONS)
        .expect("embedded benchmark_questions.json is valid JSON");

    // Sample N questions (with replacement if num_pairs > questions.len())
    let mut rng = seed::make_rng(run_seed, seed::SUBSYSTEM_BENCHMARK);
    let selected: Vec<&BenchmarkQuestion> = if num_pairs <= questions.len() {
        let mut indices: Vec<usize> = (0..questions.len()).collect();
        indices.shuffle(&mut rng);
        indices[..num_pairs].iter().map(|&i| &questions[i]).collect()
    } else {
        (0..num_pairs)
            .map(|_| {
                let idx = rng.random_range(0..questions.len());
                &questions[idx]
            })
            .collect()
    };

    let total_judgements = num_pairs * 2; // Each pair runs both directions
    reporter.line(&format!(
        "Running benchmark for {}: {} pairs x 2 directions = {} judgements (concurrency: {})",
        display_name, num_pairs, total_judgements, concurrency
    ));
    reporter.line(&format!("Endpoint: {} | Model: {}", llm_config.endpoint, llm_config.model));

    let llm_config = Arc::new(LlmConfig {
        endpoint: llm_config.endpoint.clone(),
        model: llm_config.model.clone(),
        api_key: llm_config.api_key.clone(),
        temperature: llm_config.temperature,
        presence_penalty: llm_config.presence_penalty,
        top_p: llm_config.top_p,
        logprobs: llm_config.logprobs,
        max_tokens: llm_config.max_tokens,
        reasoning_effort: llm_config.reasoning_effort.clone(),
        chat_template_kwargs: llm_config.chat_template_kwargs.clone(),
        provider: llm_config.provider.clone(),
        request_timeout: llm_config.request_timeout,
    });

    let client = Client::new();
    let semaphore = Arc::new(tokio::sync::Semaphore::new(concurrency));

    // Build all judgement tasks: for each pair, run forward (item1 vs item2) and reverse (item2 vs item1)
    struct JudgementTask {
        pair_index: usize,
        is_forward: bool,
        prompt: String,
    }

    let mut tasks: Vec<JudgementTask> = Vec::with_capacity(total_judgements);
    for (i, q) in selected.iter().enumerate() {
        let forward_prompt = build_prompt(template, &q.question, &q.item1, &q.item2, &q.item1, &q.item2, &q.target_length);
        let reverse_prompt = build_prompt(template, &q.question, &q.item2, &q.item1, &q.item2, &q.item1, &q.target_length);
        tasks.push(JudgementTask { pair_index: i, is_forward: true, prompt: forward_prompt });
        tasks.push(JudgementTask { pair_index: i, is_forward: false, prompt: reverse_prompt });
    }

    // Shuffle to avoid sequential bias
    tasks.shuffle(&mut rng);

    let wall_clock_start = Instant::now();

    // Run all judgements with bounded concurrency. `JoinSet` aborts all
    // remaining tasks automatically on early return, panic, or caller drop.
    let fatal = Arc::new(FatalSlot::new());
    let mut join_set = tokio::task::JoinSet::new();
    for task in tasks {
        let sem = semaphore.clone();
        let client = client.clone();
        let config = llm_config.clone();
        let prompt = task.prompt;
        let pair_index = task.pair_index;
        let is_forward = task.is_forward;
        let fatal = fatal.clone();
        let reporter = reporter.clone();

        join_set.spawn(async move {
            let _permit = sem.acquire().await.unwrap();
            let start = Instant::now();
            let result = send_pair_judgement_request(
                &client,
                &config,
                &prompt,
                min_logprob_coverage,
                deliberation_enabled,
            )
            .await;
            let latency = start.elapsed().as_secs_f64();

            let single = match result {
                Ok((parse_result, reply)) => {
                    let (prompt_tokens, completion_tokens) = match reply.usage {
                        Some(u) => (u.prompt_tokens, u.completion_tokens),
                        None => (0, 0),
                    };
                    SingleResult {
                        latency_secs: latency,
                        prompt_tokens,
                        completion_tokens,
                        response_len_chars: reply.content.as_ref().map_or(0, |c| c.len()),
                        category_probs: parse_result.category_probs,
                        request_error: false,
                        prompt_text: prompt,
                        response_text: reply.content.unwrap_or_else(|| "[NO CONTENT: endpoint returned null]".to_string()),
                    }
                }
                Err(LlmError::Fatal(msg)) => {
                    fatal.set(msg.clone());
                    return Err(msg);
                }
                Err(ref e) => {
                    reporter.line(&format!("\n  Error: {e}"));
                    SingleResult {
                        latency_secs: latency,
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        response_len_chars: 0,
                        category_probs: None,
                        request_error: true,
                        prompt_text: prompt,
                        response_text: format!("[REQUEST ERROR: {e}]"),
                    }
                }
            };

            // Emit progress dot
            reporter.raw(".");

            Ok((pair_index, is_forward, single))
        });
    }

    // Collect results
    let mut forward_results: Vec<Option<SingleResult>> = (0..num_pairs).map(|_| None).collect();
    let mut reverse_results: Vec<Option<SingleResult>> = (0..num_pairs).map(|_| None).collect();

    loop {
        if let Some(msg) = fatal.get() {
            return Err(Error::Endpoint(msg));
        }
        let outcome = tokio::select! {
            biased;
            msg = fatal.wait() => Err(msg),
            r = join_set.join_next() => match r {
                Some(res) => Ok(res),
                None => break,
            },
        };
        match outcome {
            Ok(Ok(Ok((pair_index, is_forward, result)))) => {
                if is_forward {
                    forward_results[pair_index] = Some(result);
                } else {
                    reverse_results[pair_index] = Some(result);
                }
            }
            Ok(Ok(Err(msg))) | Err(msg) => {
                return Err(Error::Endpoint(msg));
            }
            Ok(Err(join_err)) => {
                if join_err.is_panic() {
                    std::panic::resume_unwind(join_err.into_panic());
                }
                panic!("Benchmark task cancelled unexpectedly: {join_err}");
            }
        }
    }

    let wall_clock_secs = wall_clock_start.elapsed().as_secs_f64();
    reporter.line(&format!(" done ({:.1}s)\n", wall_clock_secs));

    // Flatten all results for aggregate stats
    let all_results: Vec<&SingleResult> = forward_results.iter()
        .chain(reverse_results.iter())
        .filter_map(|r| r.as_ref())
        .collect();

    // --- Compute stats ---

    // Throughput
    let successful: Vec<&&SingleResult> = all_results.iter().filter(|r| !r.request_error).collect();
    let successful_count = successful.len();
    let total_prompt_tokens: u64 = successful.iter().map(|r| r.prompt_tokens).sum();
    let total_completion_tokens: u64 = successful.iter().map(|r| r.completion_tokens).sum();

    let judgements_per_sec = successful_count as f64 / wall_clock_secs;

    // Latency
    let mut latencies: Vec<f64> = successful.iter().map(|r| r.latency_secs).collect();
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let percentile = |sorted: &[f64], p: f64| -> f64 {
        let idx = (p * (sorted.len() - 1) as f64).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let latency = if !latencies.is_empty() {
        Some(LatencyStats {
            p50: percentile(&latencies, 0.50),
            p95: percentile(&latencies, 0.95),
            p99: percentile(&latencies, 0.99),
            min: *latencies.first().unwrap(),
            max: *latencies.last().unwrap(),
        })
    } else {
        None
    };

    // Reliability
    let request_errors = all_results.iter().filter(|r| r.request_error).count();
    let parseable_count = all_results.iter().filter(|r| r.category_probs.is_some()).count();
    let answered_count = all_results.len() - request_errors;

    // Verdict distribution (Option 1 / Option 2)
    let mut verdict_weights = [0.0f64; 2];
    for r in &all_results {
        if let Some(probs) = r.category_probs {
            verdict_weights[0] += probs[0];
            verdict_weights[1] += probs[1];
        }
    }

    // Average response length
    let avg_response_chars: f64 = if !successful.is_empty() {
        successful.iter().map(|r| r.response_len_chars as f64).sum::<f64>() / successful.len() as f64
    } else {
        0.0
    };

    // --- Write detailed log file (when requested) ---
    let log_filename = if let Some(dir) = log_dir {
        let timestamp = {
            let secs = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_err(|e| Error::Io(format!("system clock is before 1970: {e}")))?
                .as_secs();
            // Manual UTC formatting (avoids chrono dependency)
            let s = secs % 60;
            let m = (secs / 60) % 60;
            let h = (secs / 3600) % 24;
            let days = secs / 86400;
            // Days since epoch to Y-M-D (simplified)
            let mut y = 1970i64;
            let mut remaining = days as i64;
            loop {
                let days_in_year = if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) { 366 } else { 365 };
                if remaining < days_in_year { break; }
                remaining -= days_in_year;
                y += 1;
            }
            let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
            let month_days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
            let mut mo = 0;
            for (i, &md) in month_days.iter().enumerate() {
                if remaining < md as i64 { mo = i + 1; break; }
                remaining -= md as i64;
            }
            let d = remaining + 1;
            format!("{:04}-{:02}-{:02}_{:02}{:02}{:02}", y, mo, d, h, m, s)
        };

        let (mut file, log_path) = create_unique_log_file(dir, display_name, &timestamp)?;
        let log_display = log_path.display().to_string();

        let write_err = |e: std::io::Error| Error::Io(format!("Failed to write log file {log_display}: {e}"));
        writeln!(file, "NanoJudge Benchmark Log").map_err(write_err)?;
        writeln!(file, "Generated: {} UTC", timestamp.replace('_', " ")).map_err(write_err)?;
        writeln!(file, "Judge: {} | Endpoint: {} | Model: {}", display_name, llm_config.endpoint, llm_config.model).map_err(write_err)?;
        writeln!(file, "Pairs: {} | Judgements: {} | Wall time: {:.1}s", num_pairs, total_judgements, wall_clock_secs).map_err(write_err)?;
        writeln!(file, "Parse rate: {}/{} ({:.1}%)", parseable_count, answered_count, parseable_count as f64 / answered_count.max(1) as f64 * 100.0).map_err(write_err)?;
        writeln!(file).map_err(write_err)?;

        let mut judgement_num = 0usize;
        for i in 0..num_pairs {
            for (direction, results) in [("FORWARD", &forward_results), ("REVERSE", &reverse_results)] {
                if let Some(ref result) = results[i] {
                    judgement_num += 1;
                    let status = if result.request_error {
                        "REQUEST ERROR".to_string()
                    } else if let Some(probs) = result.category_probs {
                        if !llm_config.logprobs {
                            let winner = if probs[0] > probs[1] { "Option 1" } else { "Option 2" };
                            format!("PARSED (Verdict: {winner})")
                        } else {
                            format!(
                                "PARSED (Option 1: {:.1}%, Option 2: {:.1}%)",
                                probs[0] * 100.0,
                                probs[1] * 100.0,
                            )
                        }
                    } else {
                        "FAILED TO PARSE".to_string()
                    };

                    writeln!(file, "{}", "=".repeat(80)).map_err(write_err)?;
                    writeln!(file, "#{} | Pair {} {} | {:.2}s | {}", judgement_num, i + 1, direction, result.latency_secs, status).map_err(write_err)?;
                    writeln!(file, "{}", "=".repeat(80)).map_err(write_err)?;
                    writeln!(file).map_err(write_err)?;
                    writeln!(file, "--- PROMPT ---").map_err(write_err)?;
                    writeln!(file, "{}", result.prompt_text).map_err(write_err)?;
                    writeln!(file).map_err(write_err)?;
                    writeln!(file, "--- RESPONSE ---").map_err(write_err)?;
                    writeln!(file, "{}", result.response_text).map_err(write_err)?;
                    writeln!(file).map_err(write_err)?;
                }
            }
        }
        Some(log_display)
    } else {
        None
    };

    Ok(BenchmarkReport {
        display_name: display_name.to_string(),
        endpoint: llm_config.endpoint.clone(),
        model: llm_config.model.clone(),
        num_pairs,
        total_judgements: all_results.len(),
        wall_clock_secs,
        judgements_per_sec,
        successful_count,
        total_prompt_tokens,
        total_completion_tokens,
        latency,
        request_errors,
        parseable_count,
        answered_count,
        avg_response_chars,
        logprobs: llm_config.logprobs,
        verdict_weights,
        log_filename,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::SilentReporter;

    async fn spawn_mock_judge(response_body: String) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let server = tokio::spawn(async move {
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            while let Ok((mut stream, _)) = listener.accept().await {
                let resp = resp.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });
        (endpoint, server)
    }

    fn mock_verdict_body() -> String {
        serde_json::json!({
            "choices": [{"message": {"content": "Verdict: Option 1"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4}
        })
        .to_string()
    }

    fn mock_request(endpoint: &str, log_dir: Option<PathBuf>) -> BenchmarkRequest {
        BenchmarkRequest {
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: endpoint.to_string(),
                    model: "mock-judge".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(2),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            num_pairs: 1,
            skip_probe: true,
            log_dir,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_benchmark_run_request_log_dir_none_some_and_missing() {
        let (endpoint, server) = spawn_mock_judge(mock_verdict_body()).await;

        // Default (log_dir: None) writes no log file.
        let reports = run_request(mock_request(&endpoint, None), Arc::new(SilentReporter))
            .await
            .unwrap();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].total_judgements, 2);
        assert_eq!(reports[0].parseable_count, 2);
        assert!(!reports[0].logprobs);
        assert_eq!(reports[0].verdict_weights, [2.0, 0.0]);
        assert_eq!(reports[0].log_filename, None);

        // log_dir: Some(dir) writes the log file inside that directory.
        let dir = tempfile::tempdir().unwrap();
        let reports = run_request(
            mock_request(&endpoint, Some(dir.path().to_path_buf())),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap();
        let log_file = reports[0].log_filename.as_deref().unwrap();
        assert!(Path::new(log_file).starts_with(dir.path()), "{log_file}");
        assert!(log_file.contains("benchmark_mock-judge_"), "{log_file}");
        let content = std::fs::read_to_string(log_file).unwrap();
        assert!(content.contains("NanoJudge Benchmark Log"), "{content}");
        assert!(content.contains("PARSED (Verdict: Option 1)"), "{content}");

        // Nonexistent log_dir fails fast with Error::Io.
        let err = run_request(
            mock_request(&endpoint, Some(PathBuf::from("/nonexistent-nanojudge-log-dir"))),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err:?}");

        server.abort();
    }

    #[test]
    fn test_sanitize_filename_slug() {
        assert_eq!(sanitize_filename_slug("Qwen/Qwen3-4B-Instruct"), "Qwen-Qwen3-4B-Instruct");
        assert_eq!(sanitize_filename_slug("gpt-4o (api.openai.com/v1)"), "gpt-4o-api-openai-com-v1");
        assert_eq!(sanitize_filename_slug("___leading_and_trailing___"), "leading_and_trailing");
        assert_eq!(sanitize_filename_slug("///...---"), "");
        let long_a = format!("{} (http://host-a)", "a".repeat(160));
        let long_b = format!("{} (http://host-b)", "a".repeat(160));
        let slug_a = sanitize_filename_slug(&long_a);
        let slug_b = sanitize_filename_slug(&long_b);
        assert_eq!(slug_a.len(), 150);
        assert_eq!(slug_b.len(), 150);
        assert_ne!(slug_a, slug_b);
    }

    #[test]
    fn test_create_unique_log_file_avoids_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let ts = "2026-11-29_190901";

        let (mut f1, p1) = create_unique_log_file(dir.path(), "Qwen/Qwen3-4B", ts).unwrap();
        writeln!(f1, "first").unwrap();
        let (mut f2, p2) = create_unique_log_file(dir.path(), "Qwen/Qwen3-4B", ts).unwrap();
        writeln!(f2, "second").unwrap();
        let (mut f3, p3) = create_unique_log_file(dir.path(), "Qwen/Qwen3-4B", ts).unwrap();
        writeln!(f3, "third").unwrap();

        assert_eq!(p1.file_name().unwrap(), "benchmark_Qwen-Qwen3-4B_2026-11-29_190901.log");
        assert_eq!(p2.file_name().unwrap(), "benchmark_Qwen-Qwen3-4B_2026-11-29_190901_2.log");
        assert_eq!(p3.file_name().unwrap(), "benchmark_Qwen-Qwen3-4B_2026-11-29_190901_3.log");
        assert_eq!(std::fs::read_to_string(&p1).unwrap(), "first\n");
        assert_eq!(std::fs::read_to_string(&p2).unwrap(), "second\n");
        assert_eq!(std::fs::read_to_string(&p3).unwrap(), "third\n");
    }

    #[tokio::test]
    async fn test_benchmark_populates_name1_and_name2_in_custom_template() {
        let questions: Vec<BenchmarkQuestion> = serde_json::from_str(BENCHMARK_QUESTIONS).unwrap();
        assert!(!questions.is_empty());
        for q in &questions {
            assert!(!q.item1.trim().is_empty());
            assert!(!q.item2.trim().is_empty());
            assert_ne!(q.item1.trim(), q.item2.trim());
        }

        let (endpoint, server) = spawn_mock_judge(mock_verdict_body()).await;
        let dir = tempfile::tempdir().unwrap();
        let mut req = mock_request(&endpoint, Some(dir.path().to_path_buf()));
        req.config.seed = Some(42);
        req.prompt_template = Some(
            "$criterion\nNAME1=$name1|OPT1=$option1\nNAME2=$name2|OPT2=$option2\nVerdict: Option 1\nVerdict: Option 2"
                .into(),
        );

        let reports = run_request(req, Arc::new(SilentReporter)).await.unwrap();
        server.abort();

        let log_content = std::fs::read_to_string(reports[0].log_filename.as_deref().unwrap()).unwrap();
        let name1_lines: Vec<(&str, &str)> = log_content
            .lines()
            .filter_map(|l| l.strip_prefix("NAME1=")?.split_once("|OPT1="))
            .collect();
        let name2_lines: Vec<(&str, &str)> = log_content
            .lines()
            .filter_map(|l| l.strip_prefix("NAME2=")?.split_once("|OPT2="))
            .collect();

        assert_eq!(name1_lines.len(), 2, "{log_content}");
        assert_eq!(name2_lines.len(), 2, "{log_content}");

        // Forward: NAME1 == OPT1 (item1), NAME2 == OPT2 (item2), both non-empty and distinct.
        let (fwd_n1, fwd_o1) = name1_lines[0];
        let (fwd_n2, fwd_o2) = name2_lines[0];
        assert!(!fwd_n1.is_empty());
        assert!(!fwd_n2.is_empty());
        assert_eq!(fwd_n1, fwd_o1);
        assert_eq!(fwd_n2, fwd_o2);
        assert_ne!(fwd_n1, fwd_n2);

        // Reverse: NAME1/NAME2 swap along with OPT1/OPT2.
        let (rev_n1, rev_o1) = name1_lines[1];
        let (rev_n2, rev_o2) = name2_lines[1];
        assert_eq!(rev_n1, rev_o1);
        assert_eq!(rev_n2, rev_o2);
        assert_eq!(rev_n1, fwd_n2);
        assert_eq!(rev_n2, fwd_n1);
    }

    fn mock_logprobs_body(p1: f64, p2: f64) -> String {
        serde_json::json!({
            "choices": [{
                "message": {"content": "Verdict: Option 1"},
                "logprobs": {
                    "content": [
                        {"token": "Verdict: Option ", "top_logprobs": [{"token": "Verdict: Option ", "logprob": 0.0}]},
                        {"token": "1", "top_logprobs": [
                            {"token": "1", "logprob": p1.ln()},
                            {"token": "2", "logprob": p2.ln()}
                        ]}
                    ]
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4}
        })
        .to_string()
    }

    #[tokio::test]
    async fn test_benchmark_accumulates_soft_logprob_weights_and_ties() {
        // Exact [0.5, 0.5] ties split evenly instead of counting as Option 1 wins.
        let (endpoint, server) = spawn_mock_judge(mock_logprobs_body(0.5, 0.5)).await;
        let dir = tempfile::tempdir().unwrap();
        let mut req = mock_request(&endpoint, Some(dir.path().to_path_buf()));
        req.config.logprobs = Some(true);
        let reports = run_request(req, Arc::new(SilentReporter)).await.unwrap();
        server.abort();

        assert_eq!(reports[0].parseable_count, 2);
        assert!(reports[0].logprobs);
        assert!((reports[0].verdict_weights[0] - 1.0).abs() < 1e-9, "{:?}", reports[0].verdict_weights);
        assert!((reports[0].verdict_weights[1] - 1.0).abs() < 1e-9, "{:?}", reports[0].verdict_weights);
        let log_content = std::fs::read_to_string(reports[0].log_filename.as_deref().unwrap()).unwrap();
        assert!(log_content.contains("PARSED (Option 1: 50.0%, Option 2: 50.0%)"), "{log_content}");

        // Fractional [0.75, 0.25] probabilities accumulate soft weights (1.5 / 0.5 over 2 judgements).
        let (endpoint, server) = spawn_mock_judge(mock_logprobs_body(0.75, 0.25)).await;
        let mut req = mock_request(&endpoint, Some(dir.path().to_path_buf()));
        req.config.logprobs = Some(true);
        let reports = run_request(req, Arc::new(SilentReporter)).await.unwrap();
        server.abort();

        assert_eq!(reports[0].parseable_count, 2);
        assert!((reports[0].verdict_weights[0] - 1.5).abs() < 1e-9, "{:?}", reports[0].verdict_weights);
        assert!((reports[0].verdict_weights[1] - 0.5).abs() < 1e-9, "{:?}", reports[0].verdict_weights);
        let log_content = std::fs::read_to_string(reports[0].log_filename.as_deref().unwrap()).unwrap();
        assert!(log_content.contains("PARSED (Option 1: 75.0%, Option 2: 25.0%)"), "{log_content}");
    }

    #[tokio::test]
    async fn test_benchmark_aborts_tasks_when_future_dropped() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::Notify;

        let requests = Arc::new(AtomicUsize::new(0));
        let first_started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());

        let (req_srv, start_srv, rel_srv) = (requests.clone(), first_started.clone(), release.clone());
        let server = tokio::spawn(async move {
            let body = mock_verdict_body();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            while let Ok((mut stream, _)) = listener.accept().await {
                let (req_c, start_c, rel_c, resp) = (req_srv.clone(), start_srv.clone(), rel_srv.clone(), resp.clone());
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    req_c.fetch_add(1, Ordering::SeqCst);
                    start_c.notify_one();
                    rel_c.notified().await;
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let mut req = mock_request(&endpoint, None);
        req.num_pairs = 5;
        req.config.judge.as_mut().unwrap()[0].concurrency = Some(1);

        tokio::select! {
            res = run_request(req, Arc::new(SilentReporter)) => {
                panic!("benchmark should have been cancelled before completing: {res:?}");
            }
            _ = first_started.notified() => {}
        }

        // Release the blocked server handler and yield: if remaining tasks were
        // detached instead of aborted on drop, they would now fire requests 2..10.
        release.notify_waiters();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(requests.load(Ordering::SeqCst), 1);

        server.abort();
    }
}
