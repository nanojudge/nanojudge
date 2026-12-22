/// nanojudge-bench: Synthetic benchmark harness for NanoJudge ranking accuracy.
///
/// Stands up a fake OpenAI-compatible endpoint backed by a secret strength table,
/// points the real NanoJudge CLI at it, and measures how well the engine recovers
/// the true item ordering across many independent trials.
mod metrics;
mod server;
mod trial;

use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "nanojudge-bench",
    about = "Synthetic benchmark for NanoJudge ranking accuracy"
)]
struct Args {
    /// Number of synthetic items per trial.
    #[arg(short = 'n', long)]
    items: usize,

    /// Average judgements per item.
    #[arg(long)]
    judgements_per_item: usize,

    /// Number of independent trials to run.
    #[arg(short, long)]
    trials: usize,

    /// Variance of the true strength distribution (normal, mean 0). Named to
    /// parallel the model's `--prior-tau2`: the run is calibrated when
    /// `actual_tau2 == prior_tau2`.
    #[arg(long)]
    actual_tau2: f64,

    /// The model's prior variance on strengths, forwarded to the CLI as
    /// `--prior-tau2`. This is what the model *believes* the spread is (drives
    /// both the fit and the target prediction). Omit to use the CLI's default
    /// (10). Set equal to `--actual-tau2` for a calibrated run.
    #[arg(long)]
    prior_tau2: Option<f64>,

    /// How many top positions to include in the displacement metric.
    #[arg(long)]
    report_top_k: usize,

    /// Master RNG seed (omit for OS entropy).
    #[arg(long)]
    seed: Option<u64>,

    /// Judgement distribution: "uniform" or "top-heavy".
    #[arg(long)]
    judgement_distribution: String,

    /// Top-heavy selection sharpness forwarded to the CLI. Omit to use the CLI's
    /// default (0.7).
    #[arg(long)]
    selection_sharpness: Option<f64>,

    /// How many top places top-heavy selection aims to settle, forwarded to
    /// the CLI. Omit to use the CLI's default (1 = first place).
    #[arg(long)]
    selection_top_k: Option<usize>,

    /// Random draws per refit for the top-k chance estimate, forwarded to the
    /// CLI. Omit to use the CLI's default (1000).
    #[arg(long)]
    selection_draws: Option<usize>,

    /// Top-heavy selection cutoff forwarded to the CLI. Omit to use the CLI's
    /// default (0 = no cutoff).
    #[arg(long)]
    cutoff: Option<f64>,

    /// Top-heavy coverage pull forwarded to the CLI. Omit to use the CLI's
    /// default (1 = proportional-fair).
    #[arg(long)]
    coverage: Option<f64>,

    /// Early-stop confidence forwarded to the CLI: end a top-heavy run once
    /// the probability that every item is on its likelier side of the top-k
    /// boundary (the product of per-item side probabilities) reaches this
    /// value. In
    /// (0.5, 1.0). Omit for no early stop (the CLI has no default — the run
    /// then always uses its full budget).
    #[arg(long)]
    stop_confidence: Option<f64>,

    /// Minimum uniform-stage edges per item forwarded to the CLI, before
    /// top-heavy concentration engages. Omit to use the CLI's default (2).
    #[arg(long)]
    min_uniform_edges: Option<usize>,

    /// Judgement attempts to schedule before refitting the scoring model.
    /// Smaller values refit more often (more adaptive pairing, more overhead).
    /// Default: enough judgements for every item to appear at least once.
    #[arg(long)]
    judgements_per_refit: Option<usize>,

    /// Number of independent samples used to estimate each verdict-token
    /// distribution. One judgement still counts as one judgement regardless
    /// of this value. Default: 1 (a hard judgement).
    #[arg(long, default_value_t = 1)]
    samples_per_judgement: usize,

    /// How many items each judgement compares at once: 2 (pairwise, default) up
    /// to 9. Above 2, each LLM call ranks the whole lineup; `judgements` then
    /// counts LLM calls, so the accuracy-per-judgement curve is directly
    /// comparable to pairwise.
    #[arg(long, default_value_t = 2)]
    lineup_size: usize,

    /// Repeat identical ordered matchups with the same verdict (models a
    /// non-reasoning, no-deliberation judge where CLI result reuse applies).
    /// Omit (default) for independent draws on repeat matchups (models a judge
    /// with reasoning/deliberation).
    #[arg(long)]
    deterministic_repeats: bool,

    /// Path to the nanojudge binary (auto-detected from sibling binary if omitted).
    #[arg(long)]
    bin: Option<PathBuf>,

    /// How many trials to run concurrently. Each trial spawns its own CLI
    /// subprocess, so this parallelizes across cores. Omitted: half the logical
    /// cores (or 1 if that can't be determined).
    #[arg(long)]
    concurrency: Option<usize>,

    /// Print per-trial results to stderr.
    #[arg(short, long)]
    verbose: bool,
}

/// Current UTC time as "YYYY-MM-DD HH:MM:SS", using only std (no chrono
/// dependency) — mirrors the manual civil-date conversion used in
/// nanojudge-cli's benchmark log. UTC, so it reads ~1h behind a BST wall clock.
fn utc_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let s = secs % 60;
    let m = (secs / 60) % 60;
    let h = (secs / 3600) % 24;
    let days = secs / 86400;
    let mut y = 1970i64;
    let mut remaining = days as i64;
    loop {
        let days_in_year = if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) { 366 } else { 365 };
        if remaining < days_in_year {
            break;
        }
        remaining -= days_in_year;
        y += 1;
    }
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let month_days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut mo = 0;
    for (i, &md) in month_days.iter().enumerate() {
        if remaining < md as i64 {
            mo = i + 1;
            break;
        }
        remaining -= md as i64;
    }
    let d = remaining + 1;
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02}", y, mo, d, h, m, s)
}

fn find_nanojudge_binary(override_path: Option<PathBuf>) -> PathBuf {
    if let Some(path) = override_path {
        if !path.exists() {
            eprintln!("Error: specified binary not found: {}", path.display());
            std::process::exit(1);
        }
        return path;
    }

    let bench_exe = std::env::current_exe().expect("failed to locate current executable");
    let bin_dir = bench_exe.parent().expect("failed to get binary directory");
    let candidate = bin_dir.join("nanojudge");

    if !candidate.exists() {
        eprintln!(
            "Error: nanojudge binary not found at {}\n\
             Build it first with: cargo build --bin nanojudge",
            candidate.display()
        );
        std::process::exit(1);
    }

    candidate
}

/// Owned trial configuration shared (via `Arc`) across the concurrent trial
/// tasks. Each task borrows a `trial::TrialConfig` from this for its run; owning
/// the `String`/`PathBuf` here is what lets the spawned tasks be `'static`.
struct SharedTrialConfig {
    num_items: usize,
    judgements_per_item: usize,
    actual_tau2: f64,
    prior_tau2: Option<f64>,
    samples_per_judgement: usize,
    judgement_distribution: String,
    selection_sharpness: Option<f64>,
    selection_top_k: Option<usize>,
    selection_draws: Option<usize>,
    cutoff: Option<f64>,
    coverage: Option<f64>,
    stop_confidence: Option<f64>,
    min_uniform_edges: Option<usize>,
    judgements_per_refit: Option<usize>,
    lineup_size: usize,
    deterministic_repeats: bool,
    nanojudge_bin: PathBuf,
}

/// Lineup sizes the CLI accepts. Mirrors `nanojudge_core::constants`; the bench
/// drives the CLI as a subprocess and deliberately has no dependency on it.
const MIN_LINEUP_SIZE: usize = 2;
const MAX_LINEUP_SIZE: usize = 9;

#[tokio::main]
async fn main() {
    let args = Args::parse();

    if !(MIN_LINEUP_SIZE..=MAX_LINEUP_SIZE).contains(&args.lineup_size) {
        eprintln!("Error: --lineup-size must be between {MIN_LINEUP_SIZE} and {MAX_LINEUP_SIZE}");
        std::process::exit(1);
    }
    if args.samples_per_judgement == 0 {
        eprintln!("Error: --samples-per-judgement must be at least 1");
        std::process::exit(1);
    }
    let min_items = args.lineup_size;
    if args.items < min_items {
        eprintln!("Error: need at least {min_items} items");
        std::process::exit(1);
    }
    if args.judgements_per_item == 0 {
        eprintln!("Error: --judgements-per-item must be at least 1");
        std::process::exit(1);
    }
    if args.trials == 0 {
        eprintln!("Error: need at least 1 trial");
        std::process::exit(1);
    }
    if !args.actual_tau2.is_finite() || args.actual_tau2 <= 0.0 {
        eprintln!("Error: --actual-tau2 must be a positive finite number");
        std::process::exit(1);
    }
    if args.judgement_distribution != "uniform" && args.judgement_distribution != "top-heavy" {
        eprintln!("Error: --judgement-distribution must be \"uniform\" or \"top-heavy\"");
        std::process::exit(1);
    }

    let nanojudge_bin = find_nanojudge_binary(args.bin);

    let master_seed = args.seed.unwrap_or_else(rand::random::<u64>);
    let top_k = resolve_report_top_k(args.report_top_k, args.items);

    // Default concurrency: half the logical cores, or 1 if the count is
    // unavailable. At least 1 either way.
    let concurrency = args.concurrency.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).max(1))
            .unwrap_or(1)
    });
    if concurrency == 0 {
        eprintln!("Error: --concurrency must be at least 1");
        std::process::exit(1);
    }

    let judgements_per_trial = args
        .judgements_per_item
        .checked_mul(args.items)
        .unwrap_or_else(|| {
            eprintln!("Error: judgement budget calculation overflow");
            std::process::exit(1);
        })
        .div_ceil(args.lineup_size);

    eprintln!("NanoJudge Synthetic Benchmark");
    eprintln!("  Items: {}", args.items);
    eprintln!("  Judgements per item: {}", args.judgements_per_item);
    eprintln!("  Trials: {}", args.trials);
    eprintln!("  Judgements per trial: {}", judgements_per_trial);
    eprintln!("  Actual tau2: {:.3}", args.actual_tau2);
    eprintln!(
        "  Prior tau2: {}",
        match args.prior_tau2 {
            Some(v) => format!("{v:.3}"),
            None => "CLI default (10)".to_string(),
        }
    );
    eprintln!("  Samples per judgement: {}", args.samples_per_judgement);
    eprintln!("  Items per judgement: {}", args.lineup_size);
    eprintln!("  Deterministic repeats: {}", args.deterministic_repeats);
    eprintln!("  Report top-K: {}", top_k);
    eprintln!("  Distribution: {}", args.judgement_distribution);
    eprintln!(
        "  Min uniform edges: {}",
        match args.min_uniform_edges {
            Some(n) => n.to_string(),
            None => "CLI default (2)".to_string(),
        }
    );
    eprintln!(
        "  Judgements per refit: {}",
        match args.judgements_per_refit {
            Some(n) => n.to_string(),
            None => "CLI default (enough judgements for every item to appear once)".to_string(),
        }
    );
    eprintln!("  Inference: Laplace");
    eprintln!("  Seed: {}", master_seed);
    eprintln!("  Concurrency: {}", concurrency);
    eprintln!();

    // Owned config the concurrent tasks share by Arc.
    let shared = Arc::new(SharedTrialConfig {
        num_items: args.items,
        judgements_per_item: args.judgements_per_item,
        actual_tau2: args.actual_tau2,
        prior_tau2: args.prior_tau2,
        samples_per_judgement: args.samples_per_judgement,
        judgement_distribution: args.judgement_distribution.clone(),
        selection_sharpness: args.selection_sharpness,
        selection_top_k: args.selection_top_k,
        selection_draws: args.selection_draws,
        cutoff: args.cutoff,
        coverage: args.coverage,
        stop_confidence: args.stop_confidence,
        min_uniform_edges: args.min_uniform_edges,
        judgements_per_refit: args.judgements_per_refit,
        lineup_size: args.lineup_size,
        deterministic_repeats: args.deterministic_repeats,
        nanojudge_bin: nanojudge_bin.clone(),
    });

    // Run trials concurrently, capped at `concurrency` by a semaphore. Trials are
    // independent (each owns its fake server on its own port + its own CLI
    // subprocess), so this just spreads them across cores. The first trial
    // (t == 0) captures the example ranking table.
    let semaphore = Arc::new(tokio::sync::Semaphore::new(concurrency));
    let mut join_set: tokio::task::JoinSet<(usize, Result<trial::TrialResult, String>)> =
        tokio::task::JoinSet::new();

    for t in 0..args.trials {
        let shared = shared.clone();
        let semaphore = semaphore.clone();
        let capture_example = t == 0;
        let trial_seed = master_seed.wrapping_add(t as u64 * 1000);
        join_set.spawn(async move {
            let _permit = semaphore
                .acquire()
                .await
                .expect("semaphore unexpectedly closed");
            let config = trial::TrialConfig {
                num_items: shared.num_items,
                judgements_per_item: shared.judgements_per_item,
                actual_tau2: shared.actual_tau2,
                prior_tau2: shared.prior_tau2,
                samples_per_judgement: shared.samples_per_judgement,
                judgement_distribution: &shared.judgement_distribution,
                selection_sharpness: shared.selection_sharpness,
                selection_top_k: shared.selection_top_k,
                selection_draws: shared.selection_draws,
                cutoff: shared.cutoff,
                coverage: shared.coverage,
                stop_confidence: shared.stop_confidence,
                min_uniform_edges: shared.min_uniform_edges,
                judgements_per_refit: shared.judgements_per_refit,
                lineup_size: shared.lineup_size,
                deterministic_repeats: shared.deterministic_repeats,
                nanojudge_bin: &shared.nanojudge_bin,
            };
            let res = trial::run(&config, trial_seed, top_k, capture_example).await;
            (t, res)
        });
    }

    let mut results: Vec<trial::TrialResult> = Vec::with_capacity(args.trials);
    let mut errors = 0usize;
    let mut completed = 0usize;

    // Trials complete out of order; collect as they finish (aggregate stats are
    // order-independent, and only t == 0 carries the example ranking).
    while let Some(joined) = join_set.join_next().await {
        let (t, res) = joined.expect("trial task panicked");
        completed += 1;
        match res {
            Ok(result) => {
                if args.verbose {
                    eprintln!(
                        "{}  Trial {:>4}/{}: rho={:.4}  top1-off={:.1}  top{}-off={:.2}  judgements={}  {:.1}s",
                        utc_timestamp(),
                        t + 1,
                        args.trials,
                        result.spearman_rho,
                        result.top_1_displacement,
                        top_k,
                        result.top_k_displacement,
                        result.judgements,
                        result.duration.as_secs_f64(),
                    );
                } else {
                    eprintln!(
                        "{}  Completed {}/{} (trial {})",
                        utc_timestamp(),
                        completed,
                        args.trials,
                        t + 1,
                    );
                }
                results.push(result);
            }
            Err(e) => {
                errors += 1;
                eprintln!("{}  Trial {} FAILED: {}", utc_timestamp(), t + 1, e);
            }
        }
    }

    if results.is_empty() {
        eprintln!("All {} trials failed.", args.trials);
        std::process::exit(1);
    }

    print_convergence(&results, top_k);
    print_summary(&results, top_k, errors);

    // Show one example ranking (captured from the first trial) so the actual
    // output is visible, not just the aggregate metrics.
    if let Some(table) = results.iter().find_map(|r| r.example_ranking.as_ref()) {
        println!();
        println!("Example ranking (trial 1):");
        println!();
        print!("{table}");
    }
}

// ---------------------------------------------------------------------------
// Summary output
// ---------------------------------------------------------------------------

/// Print the mean accuracy metrics after each refit, showing how the ranking
/// converges as judgements accumulate. Each cell is averaged across all trials.
fn print_convergence(results: &[trial::TrialResult], top_k: usize) {
    let num_refits = results
        .iter()
        .map(|r| r.per_refit.len())
        .min()
        .unwrap_or(0);
    if num_refits == 0 {
        return;
    }

    println!("Per-refit convergence (mean across {} trials)", results.len());
    println!();
    println!(
        "  {:>5} {:>12} {:>10} {:>10} {:>10}",
        "Refit",
        "Judgements",
        "rho",
        "Top-1",
        format!("Top-{top_k}"),
    );
    println!(
        "  {:>5} {:>12} {:>10} {:>10} {:>10}",
        "-----", "-----------", "---", "-----", "-----"
    );
    for refit in 0..num_refits {
        let judgements: Vec<f64> = results.iter().map(|res| res.per_refit[refit].judgements as f64).collect();
        let rhos: Vec<f64> = results.iter().map(|res| res.per_refit[refit].spearman_rho).collect();
        let top1: Vec<f64> = results.iter().map(|res| res.per_refit[refit].top_1_displacement).collect();
        let topk: Vec<f64> = results.iter().map(|res| res.per_refit[refit].top_k_displacement).collect();
        println!(
            "  {:>5} {:>12} {:>10.6} {:>10.4} {:>10.4}",
            refit + 1,
            mean(&judgements) as usize,
            mean(&rhos),
            mean(&top1),
            mean(&topk),
        );
    }
    println!();
}

fn print_summary(results: &[trial::TrialResult], top_k: usize, errors: usize) {
    let rhos: Vec<f64> = results.iter().map(|r| r.spearman_rho).collect();
    let top1_disp: Vec<f64> = results.iter().map(|r| r.top_1_displacement).collect();
    let topk_disp: Vec<f64> = results.iter().map(|r| r.top_k_displacement).collect();
    let times: Vec<f64> = results.iter().map(|r| r.duration.as_secs_f64()).collect();

    println!("Results ({} trials, {} errors)", results.len(), errors);
    println!();
    println!(
        "  {:<20} {:>10} {:>10} {:>10} {:>10}",
        "Metric", "Mean", "Std", "Min", "Max"
    );
    println!(
        "  {:<20} {:>10} {:>10} {:>10} {:>10}",
        "------", "----", "---", "---", "---"
    );
    println!(
        "  {:<20} {:>10.6} {:>10.6} {:>10.6} {:>10.6}",
        "Spearman rho",
        mean(&rhos),
        std_dev(&rhos),
        fmin(&rhos),
        fmax(&rhos),
    );
    println!(
        "  {:<20} {:>10.4} {:>10.4} {:>10.4} {:>10.4}",
        "Top-1 displacement",
        mean(&top1_disp),
        std_dev(&top1_disp),
        fmin(&top1_disp),
        fmax(&top1_disp),
    );
    println!(
        "  {:<20} {:>10.4} {:>10.4} {:>10.4} {:>10.4}",
        format!("Top-{top_k} displacement"),
        mean(&topk_disp),
        std_dev(&topk_disp),
        fmin(&topk_disp),
        fmax(&topk_disp),
    );
    println!(
        "  {:<20} {:>9.3}s {:>9.3}s {:>9.3}s {:>9.3}s",
        "Time/trial",
        mean(&times),
        std_dev(&times),
        fmin(&times),
        fmax(&times),
    );
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn std_dev(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

fn fmin(v: &[f64]) -> f64 {
    v.iter().fold(f64::INFINITY, |a, &b| a.min(b))
}

fn resolve_report_top_k(report_top_k: usize, items: usize) -> usize {
    report_top_k.clamp(1, items)
}

fn fmax(v: &[f64]) -> f64 {
    v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_report_top_k_allows_full_item_count() {
        assert_eq!(resolve_report_top_k(0, 3), 1);
        assert_eq!(resolve_report_top_k(1, 3), 1);
        assert_eq!(resolve_report_top_k(2, 3), 2);
        assert_eq!(resolve_report_top_k(3, 3), 3);
        assert_eq!(resolve_report_top_k(5, 3), 3);
    }
}
