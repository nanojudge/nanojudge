use nanojudge_core::{
    calculate_budget, criterion_hash, item_hash, judge_hash,
    judgements_needed_for_every_item_to_appear_once, lineup_verdict_to_edges, prompt_hash,
    run_scoring, Edge, EngineConfig, JudgeInfo, JudgementDistribution, JudgementSlot,
    LineupVerdict, RankingEngine, ScoringOptions,
};
use nanojudge_core::seed;
use rand::seq::SliceRandom;
use reqwest::Client;
use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::OnceCell;

use crate::args::{ConfigArgs, OutputFormat, RankArgs};
use crate::config;
use crate::Error;
use crate::items::{Item, load_items, validate_items};
use crate::jsonl::JsonlWriter;
use crate::llm::{FatalSlot, JudgementError, LineupJudgementResult, LlmConfig, PairJudgementResult, judge_pair, judge_lineup};
use crate::output::{self, RankingOutput};
use crate::parse::ParseResult;
use crate::prompt::{build_lineup_prompt, build_prompt};
use crate::report::Reporter;
use crate::resolve::{
    resolve_config, resolve_config_with_template, resolve_judgements_per_item, resolve_judges,
    ResolvedConfig, ResolvedJudge,
};

#[derive(Default)]
struct JudgeStats {
    input_tokens: u64,
    output_tokens: u64,
    max_tokens_hits: usize,
    total_responses: usize,
    wall_time_sum: f64,
    collection_count: usize,
}

/// Report max_tokens warnings (always, not just verbose).
fn print_max_tokens_warnings(
    judges: &[ResolvedJudge],
    judge_stats: &[JudgeStats],
    reporter: &dyn Reporter,
) {
    let mut any_max_tokens_hit = false;
    for (judge, stats) in judges.iter().zip(judge_stats) {
        if stats.max_tokens_hits > 0 {
            any_max_tokens_hit = true;
            reporter.line(&format!(
                "Warning: {} hit max_tokens on {}/{} responses.",
                judge.display_name, stats.max_tokens_hits, stats.total_responses,
            ));
        }
    }
    if any_max_tokens_hit {
        reporter.line("Consider increasing max_tokens or adjusting the length instruction in the prompt.");
    }
}

/// One judgement and the temperature its request was sent at.
struct Judged<R> {
    result: R,
    temperature: f64,
}

/// Judgement results keyed by (judge index, prompt hash). A judge with
/// deliberation off and `reasoning_effort = "none"` answers an identical prompt
/// identically when its verdict isn't sampled: in pairwise logprobs mode, or at
/// temperature 0 (lineup judgements of 3+ items sample earlier ranks before
/// conditioning later ones, so they are only deterministic at temperature 0). A
/// repeat then reuses the stored result instead of being sent again. It still
/// counts as a judgement of its own, like any other. Loaded judgements fill the
/// cache too (see `loaded_reuse_entries`).
type ReuseCache<R> = HashMap<(usize, u64), ReuseCell<R>>;

/// One prompt's entry in a `ReuseCache`: empty until a judgement with a verdict
/// fills it.
type ReuseCell<R> = Arc<OnceCell<Arc<Judged<R>>>>;

/// Why a judgement did not fill its reuse cell.
enum Unfilled<R> {
    Failed(JudgementError),
    NoVerdict(Arc<Judged<R>>),
}

/// Send a judgement, or reuse the identical prompt's result when `cell` is
/// given. Concurrent copies of a prompt wait for the first to finish. Only a
/// judgement with a verdict fills the cell, so after a failed request or an
/// unparseable reply the next copy is sent for real. Returns the judgement and
/// whether it was reused.
async fn judge_or_reuse<R, Fut>(
    cell: Option<ReuseCell<R>>,
    has_verdict: fn(&R) -> bool,
    send: impl FnOnce() -> Fut,
) -> Result<(Arc<Judged<R>>, bool), JudgementError>
where
    Fut: Future<Output = Result<Judged<R>, JudgementError>>,
{
    let Some(cell) = cell else {
        return send().await.map(|judged| (Arc::new(judged), false));
    };
    let mut sent = false;
    let outcome = cell
        .get_or_try_init(|| async {
            sent = true;
            let judged = Arc::new(send().await.map_err(Unfilled::Failed)?);
            if has_verdict(&judged.result) {
                Ok(judged)
            } else {
                Err(Unfilled::NoVerdict(judged))
            }
        })
        .await;
    match outcome {
        Ok(judged) => Ok((judged.clone(), !sent)),
        Err(Unfilled::Failed(e)) => Err(e),
        Err(Unfilled::NoVerdict(judged)) => Ok((judged, false)),
    }
}

fn propagate_join_error(join_err: tokio::task::JoinError) -> ! {
    if join_err.is_panic() {
        std::panic::resume_unwind(join_err.into_panic());
    }
    panic!("Judgement task cancelled unexpectedly: {join_err}");
}

/// Called when a worker's result oneshot closes without a value (meaning a
/// worker task for that judge panicked or was unexpectedly cancelled). Clears
/// pending work for that judge and re-raises the worker's panic payload.
async fn propagate_worker_panic<J>(
    workers: &mut tokio::task::JoinSet<()>,
    queue: &std::sync::Mutex<std::collections::VecDeque<J>>,
) -> ! {
    queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
    while let Some(res) = workers.join_next().await {
        if let Err(join_err) = res {
            propagate_join_error(join_err);
        }
    }
    panic!("Judgement worker exited without delivering a result");
}

/// Whether a judge's repeated prompts reuse earlier results (see `ReuseCache`).
fn reuses_results(judge: &ResolvedJudge, deliberation_enabled: bool, lineup_size: usize) -> bool {
    !deliberation_enabled
        && judge.reasoning_effort.as_deref() == Some("none")
        && ((judge.logprobs && lineup_size == 2) || judge.temperature == 0.0)
}

/// A loaded judgement that repeats of its prompt in this run reuse. `record`
/// passed `load_edges`, so its verdict fields are valid.
struct LoadedReuse {
    key: (usize, u64),
    record: serde_json::Value,
    temperature: f64,
    hit_max_tokens: bool,
    logprob_coverage: Option<f64>,
    response_text: Option<String>,
    reasoning_text: Option<String>,
}

/// Pick the loaded judgements this run can reuse. A loaded judgement qualifies
/// when its judge reuses results in this run and it was made with the same
/// deliberation, `reasoning_effort`, `provider` and `chat_template_kwargs`,
/// at temperature 0 in text mode or lineup mode (size >= 3), and — in logprobs
/// mode — with a `logprob_coverage` that clears the judge's
/// `min_logprob_coverage` for this run. Every judge in `records` must be in
/// `judges`.
fn loaded_reuse_entries(
    records: Vec<serde_json::Value>,
    judges: &[ResolvedJudge],
    deliberation_enabled: bool,
    lineup_size: usize,
    path: &Path,
) -> crate::Result<Vec<LoadedReuse>> {
    let field = |record: &serde_json::Value, name: &str| -> crate::Result<serde_json::Value> {
        match record.get(name) {
            Some(v) => Ok(v.clone()),
            None => Err(Error::Input(format!("A judgement in {} has no {name} field", path.display()))),
        }
    };
    let malformed = |name: &str| -> Error {
        Error::Input(format!("A judgement in {} has a malformed {name} field", path.display()))
    };
    let mut entries = Vec::new();
    for record in records {
        let judge_id = judge_hash(
            record["judge_endpoint"].as_str().expect("load_edges requires judge_endpoint"),
            record["judge_model"].as_str().expect("load_edges requires judge_model"),
        );
        let judge_idx = judges
            .iter()
            .position(|j| j.judge_id == judge_id)
            .expect("seed_prior_edges requires every loaded judge to be in the run");
        let judge = &judges[judge_idx];
        if !reuses_results(judge, deliberation_enabled, lineup_size) {
            continue;
        }
        let same_settings = field(&record, "logprobs")? == serde_json::json!(judge.logprobs)
            && field(&record, "deliberation")? == serde_json::json!(deliberation_enabled)
            && field(&record, "reasoning_effort")? == serde_json::json!(judge.reasoning_effort)
            && field(&record, "provider")? == serde_json::json!(judge.provider)
            && field(&record, "chat_template_kwargs")? == serde_json::json!(judge.chat_template_kwargs);
        if !same_settings {
            continue;
        }
        let hash_val = field(&record, "prompt_hash")?;
        let hash = match hash_val.as_str() {
            Some(h) if h.len() == 16 => u64::from_str_radix(h, 16).map_err(|_| malformed("prompt_hash"))?,
            _ => return Err(malformed("prompt_hash")),
        };
        let temperature = field(&record, "temperature")?.as_f64().ok_or_else(|| malformed("temperature"))?;
        if (!judge.logprobs || lineup_size > 2) && temperature != 0.0 {
            continue;
        }
        let hit_max_tokens = field(&record, "hit_max_tokens")?.as_bool().ok_or_else(|| malformed("hit_max_tokens"))?;
        let logprob_coverage = if judge.logprobs {
            let cov = field(&record, "logprob_coverage")?
                .as_f64()
                .ok_or_else(|| malformed("logprob_coverage"))?;
            if !cov.is_finite() || cov <= 0.0 {
                return Err(malformed("logprob_coverage"));
            }
            if cov < judge.min_logprob_coverage {
                continue;
            }
            Some(cov)
        } else {
            None
        };
        // A text field is absent when its run didn't save it, and null when the
        // endpoint returned none; either way there is no text to carry over.
        let text = |name: &str| record.get(name).and_then(|v| v.as_str()).map(str::to_owned);
        let response_text = text("response");
        let reasoning_text = text("reasoning");
        entries.push(LoadedReuse {
            key: (judge_idx, hash),
            record,
            temperature,
            hit_max_tokens,
            logprob_coverage,
            response_text,
            reasoning_text,
        });
    }
    Ok(entries)
}

/// Fill a reuse cache from loaded judgements, keeping the first of any repeats.
fn seed_reuse_cache<R>(
    loaded: Vec<LoadedReuse>,
    build: fn(LoadedReuse) -> R,
) -> ReuseCache<R> {
    let mut cache: ReuseCache<R> = HashMap::new();
    for l in loaded {
        let key = l.key;
        let temperature = l.temperature;
        cache.entry(key).or_insert_with(|| {
            let judged = Judged {
                result: build(l),
                temperature,
            };
            Arc::new(OnceCell::from(Arc::new(judged)))
        });
    }
    cache
}

/// A loaded pair record as a reusable result. It sent no request, so it
/// carries no retries or usage.
fn loaded_pair_result(loaded: LoadedReuse) -> PairJudgementResult {
    let probs = &loaded.record["category_probs"];
    let prob = |i: usize| probs[i].as_f64().expect("load_edges validates category_probs");
    PairJudgementResult {
        parse_result: ParseResult {
            category_probs: Some([prob(0), prob(1)]),
            logprob_coverage: loaded.logprob_coverage,
        },
        response_text: loaded.response_text,
        reasoning_text: loaded.reasoning_text,
        retries_used: 0,
        usage: None,
        hit_max_tokens: loaded.hit_max_tokens,
    }
}

/// A loaded lineup record as a reusable result, like `loaded_pair_result`.
fn loaded_lineup_result(loaded: LoadedReuse) -> LineupJudgementResult {
    let numbers = |name: &str| loaded.record[name].as_array().expect("load_edges validates lineup verdicts");
    let verdict = LineupVerdict {
        ranking: numbers("ranking").iter().map(|v| v.as_u64().expect("load_edges validates ranking") as usize).collect(),
        place_probs: numbers("place_probs").iter().map(|v| v.as_f64().expect("load_edges validates place_probs")).collect(),
    };
    LineupJudgementResult {
        verdict: Some(verdict),
        logprob_coverage: loaded.logprob_coverage,
        response_text: loaded.response_text,
        reasoning_text: loaded.reasoning_text,
        retries_used: 0,
        usage: None,
        hit_max_tokens: loaded.hit_max_tokens,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SaveTarget {
    /// Directory: reserve a fresh `{prefix}-{ts}[-{n}].jsonl` via exclusive creation.
    Directory(PathBuf),
    /// Explicit file path: open for append (preserving deliberate appends to existing files).
    File(PathBuf),
}

fn resolve_save_target(path: &Path) -> crate::Result<SaveTarget> {
    if path.is_dir() {
        Ok(SaveTarget::Directory(path.to_path_buf()))
    } else {
        // A bare filename has an empty parent, not None; treat it as ".".
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if !parent.exists() {
            return Err(Error::Io(format!("Directory {} does not exist", parent.display())));
        }
        Ok(SaveTarget::File(path.to_path_buf()))
    }
}

fn open_save_target(target: SaveTarget, prefix: &str, timestamp: u64) -> crate::Result<JsonlWriter> {
    match target {
        SaveTarget::Directory(dir) => JsonlWriter::create_unique(&dir, prefix, timestamp),
        SaveTarget::File(path) => JsonlWriter::open(path),
    }
}

fn open_save_targets(
    save_target: Option<SaveTarget>,
    failures_target: Option<SaveTarget>,
    timestamp: u64,
) -> crate::Result<(Option<JsonlWriter>, Option<JsonlWriter>)> {
    match (save_target, failures_target) {
        (Some(SaveTarget::Directory(save_dir)), Some(SaveTarget::Directory(failures_dir))) => {
            let (save, failures) = JsonlWriter::create_unique_pair(
                &save_dir,
                "judgements",
                &failures_dir,
                "failures",
                timestamp,
            )?;
            Ok((Some(save), Some(failures)))
        }
        (save_target, failures_target) => {
            let created_generated_save = matches!(save_target, Some(SaveTarget::Directory(_)));
            let save_file = save_target
                .map(|t| open_save_target(t, "judgements", timestamp))
                .transpose()?;
            let failures_file = match failures_target {
                Some(target) => match open_save_target(target, "failures", timestamp) {
                    Ok(writer) => Some(writer),
                    Err(e) => {
                        return Err(match save_file {
                            Some(writer) if created_generated_save => writer.remove_after_error(e),
                            _ => e,
                        });
                    }
                },
                None => None,
            };
            Ok((save_file, failures_file))
        }
    }
}

/// Temper a parsed verdict distribution before it becomes an edge:
/// q_i ← q_i^(1/temperature), renormalized — equivalent to dividing the
/// edge's log-odds by `temperature`. Values > 1 pull overconfident verdicts
/// toward uniform; 1.0 is the identity. One-hot (text-mode) verdicts are fixed
/// points, so only logprob-derived verdicts are affected.
///
/// Computed in log space relative to the largest entry so small sharpening
/// temperatures cannot underflow every entry to 0 and produce NaN.
pub(crate) fn temper_verdict<const N: usize>(mut dist: [f64; N], temperature: f64) -> [f64; N] {
    if temperature == 1.0 {
        return dist;
    }
    let max_q = dist.iter().copied().fold(0.0_f64, f64::max);
    assert!(max_q > 0.0, "verdict distribution must have positive mass, got {dist:?}");
    let max_ln = max_q.ln();
    let mut sum = 0.0;
    for q in dist.iter_mut() {
        *q = if *q > 0.0 {
            ((q.ln() - max_ln) / temperature).exp()
        } else {
            0.0
        };
        sum += *q;
    }
    for q in dist.iter_mut() {
        *q /= sum;
    }
    dist
}

/// Temper every edge decomposed from a lineup verdict. Tempering each edge's
/// `[p, 1 - p]` is the same as tempering the lineup's Luce strengths
/// themselves, since an edge depends only on the ratio of its two strengths.
pub(crate) fn temper_edges_in_place(edges: &mut [Edge], temperature: f64) {
    for e in edges.iter_mut() {
        e.category_probs = temper_verdict(e.category_probs, temperature);
    }
}

fn sort_and_dedup_items(
    titles: Vec<String>,
    texts: Vec<String>,
) -> crate::Result<(Vec<String>, Vec<String>, Vec<String>)> {
    let text_hashes: Vec<String> = texts.iter().map(|t| format!("{:016x}", item_hash(t))).collect();

    let mut order: Vec<usize> = (0..texts.len()).collect();
    order.sort_by(|&a, &b| text_hashes[a].cmp(&text_hashes[b]));
    let titles: Vec<String> = order.iter().map(|&i| titles[i].clone()).collect();
    let texts: Vec<String> = order.iter().map(|&i| texts[i].clone()).collect();
    let text_hashes: Vec<String> = order.iter().map(|&i| text_hashes[i].clone()).collect();

    for i in 1..text_hashes.len() {
        if text_hashes[i] == text_hashes[i - 1] {
            let (a, b) = (order[i - 1] + 1, order[i] + 1);
            return Err(Error::Input(format!(
                "Items {} and {} have identical text (hash {}). Remove the duplicate.",
                a.min(b), a.max(b), text_hashes[i],
            )));
        }
    }

    Ok((titles, texts, text_hashes))
}

/// Parse a criterion file into a list of criteria, splitting on ---CRITERION---.
fn parse_criteria(content: &str) -> Vec<String> {
    content
        .split("---CRITERION---")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Normalize non-negative finite judge weights into shares summing to 1.0.
/// Scales by the largest weight first so large finite weights (e.g. `1e308`)
/// cannot overflow their sum to infinity and tiny subnormal weights keep full
/// precision. Requires at least one positive finite weight (validated by
/// `resolve_judges`).
fn normalize_judge_weights(weights: &[f64]) -> Vec<f64> {
    let max_weight = weights.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_weight.is_finite() && max_weight > 0.0,
        "at least one judge must have a positive finite weight"
    );
    let scaled: Vec<f64> = weights.iter().map(|&w| w / max_weight).collect();
    let total: f64 = scaled.iter().sum();
    scaled.into_iter().map(|w| w / total).collect()
}

/// Assign the judgement attempts scheduled before one refit, balancing cumulative usage.
///
/// `cumulative_total` includes these judgements. Each judge's target is
/// `cumulative_total * weight`, minus what they have already been assigned. This
/// ensures even distribution over time rather than independent per-refit allocation.
/// Updates `cumulative_assigned` in place.
fn compute_judge_counts(
    judgements_before_refit: usize,
    normalized_weights: &[f64],
    cumulative_assigned: &mut [usize],
    cumulative_total: usize,
    rng: &mut impl rand::Rng,
) -> Vec<usize> {
    let num_judges = normalized_weights.len();

    let mut counts: Vec<usize> = Vec::with_capacity(num_judges);
    let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(num_judges);
    let mut assigned = 0usize;

    for (i, &w) in normalized_weights.iter().enumerate() {
        let target_this_refit = (w * cumulative_total as f64) - cumulative_assigned[i] as f64;
        let floor = (target_this_refit.floor() as usize)
            .min(judgements_before_refit.saturating_sub(assigned));
        counts.push(floor);
        if w > 0.0 {
            remainders.push((i, target_this_refit - floor as f64));
        }
        assigned += floor;
    }

    let remaining = judgements_before_refit - assigned;
    if remaining > 0 {
        // Shuffle before stable-sorting by remainder so equal-remainder ties
        // break randomly rather than always favoring lower indices (which
        // otherwise permanently correlates judges with criteria when
        // judgements_per_refit is small).
        remainders.shuffle(rng);
        remainders.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(judge_idx, _) in remainders.iter().take(remaining) {
            counts[judge_idx] += 1;
        }
    }

    for (i, &count) in counts.iter().enumerate() {
        cumulative_assigned[i] += count;
    }

    counts
}

fn assign_judgements_to_judges(
    judgements_before_refit: usize,
    normalized_weights: &[f64],
    cumulative_assigned: &mut [usize],
    cumulative_total: usize,
    rng: &mut impl rand::Rng,
) -> Vec<usize> {
    let counts = compute_judge_counts(
        judgements_before_refit,
        normalized_weights,
        cumulative_assigned,
        cumulative_total,
        rng,
    );

    let mut assignments: Vec<usize> = Vec::with_capacity(judgements_before_refit);
    for (judge_idx, &count) in counts.iter().enumerate() {
        assignments.extend(std::iter::repeat_n(judge_idx, count));
    }
    assignments.shuffle(rng);

    assignments
}

struct SeedContext<'a> {
    text_hashes: &'a [String],
    lineup_size: usize,
    run_judge_ids: &'a [u64],
    run_logprobs_mode: bool,
    per_judge_verdict_temperatures: &'a HashMap<String, f64>,
    keep_records: bool,
    verbose: bool,
}

struct PairJob {
    id_a: i64,
    id_b: i64,
    criterion_idx: usize,
    temperature: f64,
}
type PairOut = (
    Result<(Arc<Judged<PairJudgementResult>>, bool), JudgementError>,
    u64,
    Option<String>,
    u64,
    usize,
    std::time::Instant,
);
type PairReceiver = (tokio::sync::oneshot::Receiver<PairOut>, usize, i64, i64);

struct LineupJob {
    slot_ids: Vec<i64>,
    criterion_idx: usize,
    temperature: f64,
}
type LineupOut = (
    Result<(Arc<Judged<LineupJudgementResult>>, bool), JudgementError>,
    u64,
    Option<String>,
    u64,
    usize,
    std::time::Instant,
);
type LineupReceiver = (tokio::sync::oneshot::Receiver<LineupOut>, usize, Vec<i64>);

/// Minimum heap bytes per judgement held simultaneously during one refit batch
/// (pair/lineup list, judge/criterion assignments, precomputed temperatures,
/// queue job+sender, and receiver), derived directly from the actual types.
fn min_bytes_per_refit_entry(lineup_size: usize) -> usize {
    use std::mem::size_of;
    let common = 2 * size_of::<usize>() + size_of::<f64>();
    if lineup_size == 2 {
        common
            + size_of::<(i64, i64)>()
            + size_of::<(PairJob, tokio::sync::oneshot::Sender<PairOut>)>()
            + size_of::<PairReceiver>()
    } else {
        common
            + size_of::<Vec<i64>>()
            + size_of::<(LineupJob, tokio::sync::oneshot::Sender<LineupOut>)>()
            + size_of::<LineupReceiver>()
            + lineup_size.saturating_mul(size_of::<i64>())
    }
}

/// Fail cleanly at startup (before probing or creating save files) when a single
/// refit batch is too large to allocate, avoiding `capacity overflow` panics.
fn check_refit_batch_allocatable(batch: usize, lineup_size: usize) -> crate::Result<()> {
    let per_entry = min_bytes_per_refit_entry(lineup_size);
    let too_large = || {
        Error::Config(format!(
            "refit batch size ({batch} judgements) is too large to allocate; \
             lower --judgements-per-refit or --judgements-per-item"
        ))
    };
    let total_bytes = batch.checked_mul(per_entry).ok_or_else(too_large)?;
    if total_bytes > isize::MAX as usize {
        return Err(too_large());
    }
    let mut probe = Vec::<u8>::new();
    probe.try_reserve_exact(total_bytes).map_err(|_| too_large())?;
    std::hint::black_box(&probe);
    drop(probe);
    Ok(())
}

/// Load a previously saved judgements file and seed its edges into `engine`
/// before any new judgements are collected. Enforces the load-time invariants
/// (matching lineup size — via `load_edges` — plus matching logprobs mode and
/// every judge present in the current panel), remaps loaded items onto this
/// run's indices by text hash (skipping any edge whose items are not in the
/// current run), and records the survivors so they inform pairing and scoring.
/// Loaded edges are kept out of the judge balancer's ledger by design: this
/// only ever touches the engine. Returns how many loaded judgements contributed
/// at least one edge to this run, and (when `keep_records` is true) their records.
fn seed_prior_edges(
    engine: &mut RankingEngine,
    path: &Path,
    ctx: &SeedContext<'_>,
    reporter: &dyn Reporter,
) -> crate::Result<(usize, Vec<serde_json::Value>)> {
    let SeedContext {
        text_hashes,
        lineup_size,
        run_judge_ids,
        run_logprobs_mode,
        per_judge_verdict_temperatures,
        keep_records,
        verbose,
    } = *ctx;
    let (mut edges, edge_judgements, _names, file_judge_ids, file_judge_display_names, _flag_keys,
         total_judgements, file_logprobs_mode, _temps, hash_keys, records) =
        crate::score::load_edges(path, None, per_judge_verdict_temperatures, Some(lineup_size), keep_records, reporter)?;

    if edges.is_empty() {
        return Err(Error::Input(format!("No valid judgements found in {}", path.display())));
    }

    // Mixing one-hot verdicts (text mode) and full distributions (logprobs mode)
    // under one global flag is not well-defined, so require an exact match.
    if file_logprobs_mode != run_logprobs_mode {
        return Err(Error::Input(format!(
            "{} was saved in {} mode, but this run uses {} mode. Loading requires a matching logprobs mode.",
            path.display(),
            if file_logprobs_mode { "logprobs" } else { "text" },
            if run_logprobs_mode { "logprobs" } else { "text" },
        )));
    }

    // Every judge that produced a loaded edge must be a configured judge here, so
    // its verdict temperature is known and its position bias is estimated during
    // scoring. To reuse a judge's data without new comparisons, configure it with
    // weight 0 rather than dropping it.
    for (i, jid) in file_judge_ids.iter().enumerate() {
        if !run_judge_ids.contains(jid) {
            return Err(Error::Input(format!(
                "Loaded file {} contains judge \"{}\", which is not in this run's judge panel. \
                 Every judge in a loaded file must be a configured judge here. Add it to your \
                 panel with weight 0 if you don't want new comparisons from it.",
                path.display(), file_judge_display_names[i],
            )));
        }
    }

    // Remap loaded item indices onto this run's items by text hash. `hash_keys`
    // is aligned with the loaded edges' item indices; `text_hashes` is this run's
    // hash-sorted item list, so its position is the engine item id.
    let hash_to_idx: HashMap<&str, i64> = text_hashes
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i as i64))
        .collect();

    let mut seeded: Vec<Edge> = Vec::with_capacity(edges.len());
    let mut covered: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut contributing: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut lineup_slots: std::collections::BTreeMap<usize, (JudgementSlot, Vec<Option<i64>>)> =
        std::collections::BTreeMap::new();
    let mut skipped = 0usize;
    for (edge, &judgement) in edges.iter_mut().zip(&edge_judgements) {
        let h1 = hash_keys[edge.item1 as usize].as_str();
        let h2 = hash_keys[edge.item2 as usize].as_str();
        match (hash_to_idx.get(h1), hash_to_idx.get(h2)) {
            (Some(&i1), Some(&i2)) => {
                edge.item1 = i1;
                edge.item2 = i2;
                covered.insert(i1);
                covered.insert(i2);
                contributing.insert(judgement);
                if lineup_size >= 3 {
                    let (_, slots) = lineup_slots
                        .entry(judgement)
                        .or_insert_with(|| {
                            (
                                JudgementSlot {
                                    judge_id: edge.judge_id,
                                    criterion_id: edge.criterion_id,
                                },
                                vec![None; lineup_size],
                            )
                        });
                    if (edge.slot1 as usize) < lineup_size {
                        slots[edge.slot1 as usize] = Some(i1);
                    }
                    if (edge.slot2 as usize) < lineup_size {
                        slots[edge.slot2 as usize] = Some(i2);
                    }
                }
                seeded.push(*edge);
            }
            _ => skipped += 1,
        }
    }

    if seeded.is_empty() {
        return Err(Error::Input(format!(
            "None of the {} loaded judgements in {} reference items in this run. \
             Check that the file and the item list belong together.",
            total_judgements, path.display(),
        )));
    }

    engine.record_edges(&seeded);
    for (_, (slot, slots)) in lineup_slots {
        if slots.iter().all(|s| s.is_some()) {
            let full_lineup: Vec<i64> = slots.into_iter().map(Option::unwrap).collect();
            engine.record_lineup(&full_lineup, slot);
        }
    }

    if verbose {
        reporter.line(&format!(
            "Loaded {} prior judgements from {} ({} edges seeded, covering {} items, {} judges)",
            total_judgements, path.display(), seeded.len(), covered.len(), file_judge_ids.len(),
        ));
    }
    // Always report a partial loss: silently discarding part of a loaded file
    // would leave a degraded run indistinguishable from a clean one without -v.
    if skipped > 0 {
        reporter.line(&format!(
            "{skipped} of {} loaded edges skipped (referenced items not in this run)",
            edges.len()
        ));
    }
    let contributing_records = if keep_records {
        records
            .into_iter()
            .enumerate()
            .filter(|(i, _)| contributing.contains(i))
            .map(|(_, record)| record)
            .collect()
    } else {
        Vec::new()
    };
    Ok((contributing.len(), contributing_records))
}

/// Everything both runs build before their refit loop: judges, items, budget,
/// per-judge request config, criteria, output files, and the engine (with any
/// loaded judgements seeded).
struct RunSetup {
    judges: Vec<ResolvedJudge>,
    logprobs_mode: bool,
    titles: Arc<Vec<String>>,
    texts: Arc<Vec<String>>,
    text_hashes: Vec<String>,
    item_ids: Vec<i64>,
    budget: usize,
    judgements_per_refit: usize,
    judge_ids: Vec<u64>,
    judge_info: JudgeInfo,
    judge_llm_configs: Vec<Arc<LlmConfig>>,
    normalized_weights: Vec<f64>,
    judge_min_logprob_coverages: Vec<f64>,
    judge_verdict_temperatures: Vec<f64>,
    criteria: Vec<String>,
    template: Arc<String>,
    client: Client,
    save_file: Option<JsonlWriter>,
    failures_file: Option<JsonlWriter>,
    engine: RankingEngine,
    /// Loaded judgements that contributed edges to this run; None without
    /// `--load-judgements`. Added to displayed judgement counts only.
    loaded_judgements: Option<usize>,
    /// Loaded judgements that repeats of their prompts reuse.
    loaded_reuse: Vec<LoadedReuse>,
    interim_scoring_options: ScoringOptions,
    judge_display_names: Arc<Vec<String>>,
    judge_models: Arc<Vec<String>>,
    judge_endpoints: Arc<Vec<String>>,
    judge_reasoning_efforts: Arc<Vec<Option<String>>>,
    reporter: Arc<dyn Reporter>,
}

struct SetupInputs {
    judges: Vec<ResolvedJudge>,
    titles: Vec<String>,
    texts: Vec<String>,
    criteria: Vec<String>,
    load_judgements: Option<PathBuf>,
    skip_probe: bool,
    probe_records_path: Option<PathBuf>,
}

/// Build the shared run state. All validation happens here, before any LLM
/// spend. `noun` names one judgement in messages ("judgements" or "lineup
/// judgements").
async fn setup_run(
    inputs: SetupInputs,
    resolved: &ResolvedConfig,
    judgements_per_item: usize,
    noun: &str,
    reporter: Arc<dyn Reporter>,
) -> crate::Result<RunSetup> {
    let SetupInputs {
        judges,
        titles,
        texts,
        criteria,
        load_judgements,
        skip_probe,
        probe_records_path,
    } = inputs;
    let logprobs_mode = judges[0].logprobs;

    if !logprobs_mode {
        reporter.line("Warning: Running without logprobs. Requires more judgements to reach equivalent accuracy as when using logprobs.");
    }

    let (titles, texts, text_hashes) = sort_and_dedup_items(titles, texts)?;

    let item_ids: Vec<i64> = (0..texts.len() as i64).collect();

    let lineup_size = resolved.lineup_size;
    if texts.len() < lineup_size {
        return Err(Error::Config(format!(
            "lineup-size={} needs at least {} items; got {}.",
            lineup_size, lineup_size, texts.len()
        )));
    }

    // The top k cannot be larger than the list: fail here, before any LLM
    // spend, rather than at the first scoring pass. Only top-heavy uses it.
    if matches!(resolved.judgement_distribution, JudgementDistribution::TopHeavy)
        && resolved.selection_top_k > texts.len()
    {
        return Err(Error::Config(format!(
            "selection-top-k={} exceeds the number of items ({})",
            resolved.selection_top_k,
            texts.len(),
        )));
    }

    if judgements_per_item.checked_mul(texts.len()).is_none() {
        return Err(Error::Config(format!(
            "judgements-per-item={} overflows the judgement budget for {} items",
            judgements_per_item,
            texts.len(),
        )));
    }
    let budget = calculate_budget(texts.len(), judgements_per_item, lineup_size);
    let default_judgements_per_refit =
        judgements_needed_for_every_item_to_appear_once(texts.len(), lineup_size);
    let judgements_per_refit = resolved
        .judgements_per_refit
        .unwrap_or(default_judgements_per_refit);
    check_refit_batch_allocatable(judgements_per_refit.min(budget), lineup_size)?;

    // Build JudgeInfo for the core engine
    let judge_ids: Vec<u64> = judges.iter().map(|j| j.judge_id).collect();
    let judge_info = JudgeInfo {
        judge_ids: judge_ids.clone(),
        logprobs_mode,
    };

    // Build per-judge LlmConfigs and semaphores
    let judge_llm_configs: Vec<Arc<LlmConfig>> = judges.iter().map(|j| {
        Arc::new(LlmConfig {
            endpoint: j.endpoint.clone(),
            model: j.model.clone(),
            api_key: j.api_key.clone(),
            temperature: j.temperature,
            presence_penalty: j.presence_penalty,
            top_p: j.top_p,
            logprobs: j.logprobs,
            max_tokens: j.max_tokens,
            reasoning_effort: j.reasoning_effort.clone(),
            chat_template_kwargs: j.chat_template_kwargs.clone(),
            provider: j.provider.clone(),
            request_timeout: j.request_timeout,
        })
    }).collect();

    // Compute normalized weights for judgement assignment
    let raw_weights: Vec<f64> = judges.iter().map(|j| j.weight).collect();
    let normalized_weights = normalize_judge_weights(&raw_weights);
    // Per-judge min_logprob_coverage values
    let judge_min_logprob_coverages: Vec<f64> = judges.iter().map(|j| j.min_logprob_coverage).collect();
    let judge_verdict_temperatures: Vec<f64> = judges.iter().map(|j| j.verdict_temperature).collect();

    let template = Arc::new(resolved.prompt_template.clone());

    if template.contains("$name1") || template.contains("$name2") {
        let mut seen = HashMap::new();
        for (i, title) in titles.iter().enumerate() {
            if let Some(_prev) = seen.insert(title.as_str(), i) {
                return Err(Error::Input(format!(
                    "Template uses $name1/$name2 but multiple items have the same name {:?}. \
                     Rename one so the LLM can distinguish them in verdict lines.",
                    title,
                )));
            }
        }
    }

    // Weight-0 judges only contribute prior data; they send no requests.
    // Collect into a Vec before awaiting so the filter closure is not held
    // across the .await (which makes the returned future !Send for tokio::spawn).
    if !skip_probe {
        let active_judges: Vec<&ResolvedJudge> = judges.iter().filter(|j| j.weight > 0.0).collect();
        crate::probe::check_judges(
            active_judges,
            probe_records_path.as_deref(),
            reporter.as_ref(),
        )
        .await?;
    }

    let client = Client::new();
    let titles = Arc::new(titles);
    let texts = Arc::new(texts);

    if resolved.verbose {
        reporter.line(&format!(
            "Ranking {} items ({} {noun} planned, {} per item)",
            texts.len(),
            budget,
            judgements_per_item,
        ));
        if criteria.len() == 1 {
            reporter.line(&format!("Criterion: \"{}\"", criteria[0]));
        } else {
            reporter.line(&format!("Criteria ({} variants):", criteria.len()));
            for (i, c) in criteria.iter().enumerate() {
                reporter.line(&format!("  {}: \"{}\"", i + 1, c));
            }
        }

        if judges.len() == 1 {
            reporter.line(&format!(
                "Endpoint: {} | Model: {} | Verdict temperature: {}",
                judges[0].endpoint, judges[0].model, judges[0].verdict_temperature,
            ));
        } else {
            reporter.line(&format!("Judge panel ({} judges):", judges.len()));
            for (j, &norm_weight) in judges.iter().zip(&normalized_weights) {
                reporter.line(&format!(
                    "  {} — {} (concurrency: {}, weight: {:.0}%, verdict temp: {})",
                    j.display_name,
                    j.endpoint,
                    j.concurrency,
                    norm_weight * 100.0,
                    j.verdict_temperature,
                ));
            }
        }
    }

    let judgement_distribution = resolved.judgement_distribution;

    // Top-heavy selection: when active, each interim scoring pass turns the
    // posterior into per-item selection weights (sharpened uncertainty ratio
    // around the top-k boundary).
    // `None` for uniform, which needs no selection weights.
    let selection_sharpness = match judgement_distribution {
        JudgementDistribution::TopHeavy => Some(resolved.selection_sharpness),
        JudgementDistribution::Uniform => None,
    };

    let engine_config = EngineConfig {
        judgement_distribution,
        matchmaking_sharpness: resolved.matchmaking_sharpness,
        min_uniform_edges: resolved.min_uniform_edges,
        regularization_strength: resolved.regularization_strength,
        seed: resolved.seed,
    };
    let mut engine = RankingEngine::new(&item_ids, engine_config);

    // Seed prior judgements (if any) before the collection loop, so they inform
    // the very first selection pass and the final ranking. Kept out of the judge
    // balancer's ledger — this only touches the engine. The lineup-size guard in
    // load_edges rejects any file whose judgements are not this run's lineup size.
    let (loaded_judgements, loaded_reuse) = if let Some(ref load_path) = load_judgements {
        let per_judge_verdict_temps: HashMap<String, f64> = judges
            .iter()
            .map(|j| (format!("{}@{}", j.model, j.endpoint), j.verdict_temperature))
            .collect();
        let any_reusing = judges
            .iter()
            .any(|j| reuses_results(j, resolved.deliberation_enabled, lineup_size));
        let seed_ctx = SeedContext {
            text_hashes: &text_hashes,
            lineup_size,
            run_judge_ids: &judge_ids,
            run_logprobs_mode: logprobs_mode,
            per_judge_verdict_temperatures: &per_judge_verdict_temps,
            keep_records: any_reusing,
            verbose: resolved.verbose,
        };
        let (loaded, records) = seed_prior_edges(&mut engine, load_path, &seed_ctx, reporter.as_ref())?;
        let reuse = if any_reusing {
            loaded_reuse_entries(records, &judges, resolved.deliberation_enabled, lineup_size, load_path)?
        } else {
            Vec::new()
        };
        (Some(loaded), reuse)
    } else {
        (None, Vec::new())
    };

    // Validate and open save files only after all startup validation (including
    // --load-judgements) succeeds. Both targets are validated before opening
    // either. If opening the failures file still fails after reserving an
    // auto-generated judgements file, that empty file is removed (explicit
    // user-named files are never deleted on cleanup).
    let save_target = resolved
        .save_successful_judgements
        .as_deref()
        .map(resolve_save_target)
        .transpose()?;
    let failures_target = resolved
        .save_failed_judgements
        .as_deref()
        .map(resolve_save_target)
        .transpose()?;

    let save_timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| Error::Io(format!("system clock is before 1970: {e}")))?
        .as_secs();

    let (save_file, failures_file) = open_save_targets(save_target, failures_target, save_timestamp)?;

    if resolved.verbose {
        if let Some(ref writer) = save_file {
            reporter.line(&format!("Saving successful judgements to {}", writer.path().display()));
        }
        if let Some(ref writer) = failures_file {
            reporter.line(&format!("Saving failed judgements to {}", writer.path().display()));
        }
    }

    // Scoring options are constant across refits apart from `selection_seed`,
    // so build them once and share them between the pre-loop priming pass and
    // the per-refit interim scoring. Each top-heavy scoring pass replaces
    // `selection_seed` with a fresh one from the engine (see
    // `with_fresh_selection_seed`).
    let interim_scoring_options = ScoringOptions {
        confidence_level: resolved.confidence_level,
        selection_sharpness,
        selection_top_k: resolved.selection_top_k,
        selection_cutoff: resolved.selection_cutoff,
        selection_draws: resolved.selection_draws,
        selection_seed: 0,
        regularization_strength: resolved.regularization_strength,
        prior_tau2: resolved.prior_tau2,
        bias_prior_tau2: resolved.bias_prior_tau2,
        bias_prior_logit: resolved.bias_prior_logit,
    };

    // Judge display names (Arc for sharing across tasks)
    let judge_display_names: Arc<Vec<String>> = Arc::new(judges.iter().map(|j| j.display_name.clone()).collect());
    let judge_models: Arc<Vec<String>> = Arc::new(judges.iter().map(|j| j.model.clone()).collect());
    let judge_endpoints: Arc<Vec<String>> = Arc::new(judges.iter().map(|j| j.endpoint.clone()).collect());
    let judge_reasoning_efforts: Arc<Vec<Option<String>>> = Arc::new(judges.iter().map(|j| j.reasoning_effort.clone()).collect());

    Ok(RunSetup {
        judges,
        logprobs_mode,
        titles,
        texts,
        text_hashes,
        item_ids,
        budget,
        judgements_per_refit,
        judge_ids,
        judge_info,
        judge_llm_configs,
        normalized_weights,
        judge_min_logprob_coverages,
        judge_verdict_temperatures,
        criteria,
        template,
        client,
        save_file,
        failures_file,
        engine,
        loaded_judgements,
        loaded_reuse,
        interim_scoring_options,
        judge_display_names,
        judge_models,
        judge_endpoints,
        judge_reasoning_efforts,
        reporter,
    })
}

/// The shared interim scoring options with a fresh seed for this pass's top-k
/// draws, taken from the engine's random generator: different at every refit,
/// reproducible under `--seed`.
fn with_fresh_selection_seed(engine: &mut RankingEngine, scoring_options: &ScoringOptions) -> ScoringOptions {
    ScoringOptions {
        selection_seed: engine.next_selection_seed(),
        ..scoring_options.clone()
    }
}

/// Prime the rating state from any seeded edges before the loop. Without this,
/// the first selection pass runs matchmaking on flat initial ratings, ignoring
/// the loaded data entirely on refit 1. Returns true when the loaded
/// judgements already meet `stop_confidence`.
fn prime_from_seed(
    engine: &mut RankingEngine,
    item_ids: &[i64],
    scoring_options: &ScoringOptions,
    judge_info: &JudgeInfo,
    resolved: &ResolvedConfig,
    reporter: &dyn Reporter,
) -> bool {
    if engine.completed_edges.is_empty() {
        return false;
    }
    let mut early_stop = false;
    if matches!(resolved.judgement_distribution, JudgementDistribution::TopHeavy) {
        // Seeding can already push every item past `min_uniform_edges`, so the
        // first selection pass would be top-heavy and need posterior summaries
        // and top-heavy context — normally produced by the first refit's
        // interim scoring, which runs only after the first
        // `generate_pairs`/`generate_lineups`. Compute them now. And if
        // `stop_confidence` is set and the seed already meets it, stop before
        // collecting anything: the loaded data is already conclusive, so the
        // run scores it and prints the ranking with no new comparisons (this is
        // the deliberate zero-new case, not a failure).
        let scoring_options = with_fresh_selection_seed(engine, scoring_options);
        let primed = run_scoring(
            item_ids,
            &engine.completed_edges,
            &scoring_options,
            judge_info,
        );
        engine.update_from_scoring(&primed, &scoring_options);
        if let Some(c) = resolved.stop_confidence {
            let log_conf = primed.partition_log_confidence
                .expect("top-heavy interim scoring always computes selection ratios");
            if log_conf >= c.ln() {
                reporter.line(&format!(
                    "Early stop before collecting: loaded judgements already meet stop_confidence \
                     (P(every item on its likelier side of the top-{} boundary) = {:.1}% >= {:.1}%). \
                     Collecting no new comparisons.",
                    resolved.selection_top_k, log_conf.exp() * 100.0, c * 100.0,
                ));
                early_stop = true;
            }
        }
    } else {
        // Uniform mode uses `current_ratings` for info-gain matchmaking but
        // needs no `selection_weights`. A cheap MLE fit over the seed is enough
        // to make the first pass exploit the loaded data.
        engine.update_current_ratings();
    }
    early_stop
}

/// Update the rating state after a refit's edges are recorded. Runs full
/// interim scoring when something needs it (top-heavy selection weights and
/// early stopping, `--live-top`, `--emit-interim-rankings`); otherwise a cheap
/// MLE fit for matchmaking. Returns true on an early stop. `total_judgements`
/// counts this run's judgements; displayed counts add `loaded_judgements`.
#[allow(clippy::too_many_arguments)]
fn refit_interim_scoring(
    engine: &mut RankingEngine,
    item_ids: &[i64],
    scoring_options: &ScoringOptions,
    judge_info: &JudgeInfo,
    resolved: &ResolvedConfig,
    titles: &[String],
    interim_rankings: &mut Vec<(usize, Vec<String>)>,
    refits_run: usize,
    total_judgements: usize,
    loaded_judgements: Option<usize>,
    reporter: &dyn Reporter,
) -> bool {
    let top_heavy = matches!(resolved.judgement_distribution, JudgementDistribution::TopHeavy);
    let need_interim = top_heavy
        || resolved.live_top.is_some()
        || resolved.emit_interim_rankings;
    if !need_interim || engine.completed_edges.is_empty() {
        engine.update_current_ratings();
        return false;
    }

    let shown_judgements = total_judgements + loaded_judgements.unwrap_or(0);
    let mut early_stop = false;
    // Only top-heavy scoring uses the seed. A uniform run scores here just for
    // display (`--live-top`, `--emit-interim-rankings`), which must not advance
    // the engine's random generator and so change the pairing.
    let scoring_options = if top_heavy {
        with_fresh_selection_seed(engine, scoring_options)
    } else {
        scoring_options.clone()
    };
    let interim = run_scoring(
        item_ids,
        &engine.completed_edges,
        &scoring_options,
        judge_info,
    );
    if resolved.emit_interim_rankings {
        let ranked_names: Vec<String> = interim
            .rankings
            .iter()
            .map(|r| titles[r.item as usize].clone())
            .collect();
        interim_rankings.push((shown_judgements, ranked_names));
    }
    if top_heavy {
        engine.update_from_scoring(&interim, &scoring_options);
        if let Some(c) = resolved.stop_confidence {
            let log_conf = interim.partition_log_confidence
                .expect("top-heavy interim scoring always computes selection ratios");
            if log_conf >= c.ln() {
                reporter.line(&format!(
                    "Early stop: P(every item on its likelier side of the top-{} boundary) = {:.1}% >= {:.1}% after {}.",
                    resolved.selection_top_k, log_conf.exp() * 100.0, c * 100.0,
                    output::judgement_count(shown_judgements, loaded_judgements, "judgements"),
                ));
                early_stop = true;
            }
        }
    } else {
        engine.update_current_ratings();
    }
    if let Some(limit) = resolved.live_top {
        output::print_live_table(
            &interim.rankings,
            titles,
            refits_run,
            shown_judgements,
            loaded_judgements,
            limit,
            reporter,
        );
    }
    early_stop
}

/// Counters a refit loop accumulates, reported once it ends.
struct RunTotals {
    total_judgements: usize,
    /// From `RunSetup::loaded_judgements`; added to displayed counts only.
    loaded_judgements: Option<usize>,
    judgements_done: usize,
    /// Judgements that reused an identical earlier prompt's result (see
    /// `ReuseCache`). Included in `total_judgements`.
    reused_judgements: usize,
    total_retries: usize,
    failed_requests: usize,
    failed_parse: usize,
    first_request_error: Option<String>,
    judge_stats: Vec<JudgeStats>,
}

/// Format a concise parenthesized breakdown of request failures and unparseable
/// responses (plus the first request error, if any) for warnings and errors.
fn format_failure_breakdown(
    failed_requests: usize,
    failed_parse: usize,
    first_request_error: Option<&str>,
) -> String {
    let mut parts = Vec::new();
    if failed_requests > 0 {
        let noun = if failed_requests == 1 { "request failure" } else { "request failures" };
        parts.push(format!("{failed_requests} {noun}"));
    }
    if failed_parse > 0 {
        let noun = if failed_parse == 1 { "unparseable response" } else { "unparseable responses" };
        parts.push(format!("{failed_parse} {noun}"));
    }
    match (parts.is_empty(), first_request_error) {
        (true, None) => String::new(),
        (true, Some(err)) => format!(" (first error: {err})"),
        (false, None) => format!(" ({})", parts.join(", ")),
        (false, Some(err)) => format!(" ({}; first error: {err})", parts.join(", ")),
    }
}

/// Return `Error::NoResults` if nothing usable was collected, otherwise run the
/// final scoring, print the failure summary and return the structured ranking.
/// `noun` as in `setup_run`.
#[allow(clippy::too_many_arguments)]
fn finish_run(
    resolved: &ResolvedConfig,
    noun: &str,
    judges: &[ResolvedJudge],
    judge_info: &JudgeInfo,
    item_ids: &[i64],
    titles: &[String],
    text_hashes: &[String],
    engine: &RankingEngine,
    totals: RunTotals,
    early_stop: bool,
    cancelled: bool,
    interim_rankings: Vec<(usize, Vec<String>)>,
    reporter: &dyn Reporter,
) -> crate::Result<RankingOutput> {
    let RunTotals {
        total_judgements,
        loaded_judgements,
        judgements_done,
        reused_judgements,
        total_retries,
        failed_requests,
        failed_parse,
        first_request_error,
        judge_stats,
    } = totals;

    if cancelled {
        reporter.line(&format!("\nCancelled. {total_judgements} {noun} completed before interrupt."));
    }

    // Zero new judgements is a failure only when we did not deliberately stop
    // (early stop or Ctrl-C). A deliberate stop scores whatever edges exist,
    // including ones seeded from --load-judgements.
    if total_judgements == 0 && !early_stop && !cancelled {
        print_max_tokens_warnings(judges, &judge_stats, reporter);
        let detail = format_failure_breakdown(
            failed_requests,
            failed_parse,
            first_request_error.as_deref(),
        );
        return Err(Error::NoResults(format!("All {noun} failed{detail}.")));
    }
    if engine.completed_edges.is_empty() {
        return Err(Error::NoResults(format!("Cancelled before any {noun} completed. No results to score.")));
    }

    // Displayed counts include loaded judgements; the error above and the
    // success ratio below describe this run's requests only.
    let shown_judgements = total_judgements + loaded_judgements.unwrap_or(0);
    if resolved.verbose {
        reporter.line(&format!(
            "Running final scoring ({})...",
            output::judgement_count(shown_judgements, loaded_judgements, noun),
        ));
    }

    // Final scoring over all completed judgements.
    let scoring_result = run_scoring(
        item_ids,
        &engine.completed_edges,
        &ScoringOptions {
            confidence_level: resolved.confidence_level,
            selection_sharpness: None,
            selection_top_k: resolved.selection_top_k,
            selection_cutoff: resolved.selection_cutoff,
            selection_draws: resolved.selection_draws,
            selection_seed: 0,
            regularization_strength: resolved.regularization_strength,
            prior_tau2: resolved.prior_tau2,
            bias_prior_tau2: resolved.bias_prior_tau2,
            bias_prior_logit: resolved.bias_prior_logit,
        },
        judge_info,
    );

    // Failure summary: always printed, not verbose-gated. A degraded run
    // must be distinguishable from a clean one without extra flags.
    if judgements_done > 0 {
        reporter.line(&format!(
            "{} of {} judgements succeeded",
            total_judgements, judgements_done
        ));
    }
    if reused_judgements > 0 {
        reporter.line(&format!("Reused results of identical earlier prompts: {reused_judgements}"));
    }
    if total_retries > 0 {
        reporter.line(&format!("Request retries: {total_retries}"));
    }
    if failed_requests > 0 {
        reporter.line(&format!("Request failures: {failed_requests}"));
        if let Some(ref sample) = first_request_error {
            reporter.line(&format!("  First request error: {sample}"));
        }
    }
    if failed_parse > 0 {
        reporter.line(&format!("Unparseable responses: {failed_parse}"));
    }

    print_max_tokens_warnings(judges, &judge_stats, reporter);

    // Build judge_id → display_name and token count maps for output
    let judge_names: HashMap<u64, String> = judges.iter()
        .map(|j| (j.judge_id, j.display_name.clone()))
        .collect();
    let judge_tokens: HashMap<u64, (u64, u64)> = judges.iter().enumerate()
        .map(|(i, j)| (j.judge_id, (judge_stats[i].input_tokens, judge_stats[i].output_tokens)))
        .collect();
    let judge_avg_wall_time: HashMap<u64, f64> = judges.iter().enumerate()
        .map(|(i, j)| {
            let avg = if judge_stats[i].collection_count > 0 {
                judge_stats[i].wall_time_sum / judge_stats[i].collection_count as f64
            } else {
                0.0
            };
            (j.judge_id, avg)
        })
        .collect();

    Ok(RankingOutput {
        scoring: scoring_result,
        item_names: titles.to_vec(),
        item_hashes: text_hashes.to_vec(),
        edge_counts: engine.edge_counts.clone(),
        total_judgements: shown_judgements,
        loaded_judgements,
        confidence_level: resolved.confidence_level,
        judge_names,
        judge_tokens,
        judge_avg_wall_time,
        interim_rankings: if resolved.emit_interim_rankings {
            Some(interim_rankings)
        } else {
            None
        },
    })
}

/// Programmatic inputs for a ranking run (no CLI args, config file, or stdin
/// required).
///
/// `config` can be built directly in Rust, parsed from a TOML string via
/// [`config::parse_config`], or loaded from disk via [`config::load_config`].
#[derive(Default)]
pub struct RankRequest {
    /// Items to rank (at least 2, with distinct text).
    pub items: Vec<Item>,
    /// One or more criteria to judge items by (balanced across comparisons when
    /// multiple are given).
    pub criteria: Vec<String>,
    /// Ranking and judge configuration.
    pub config: config::NanojudgeConfig,
    /// Fallback bearer token for judges without `api_key` or `api_key_env`
    /// (falls back to `OPENAI_API_KEY` if unset).
    pub api_key: Option<String>,
    /// Optional raw prompt template string; overrides `config.prompt_template`
    /// without reading from disk.
    pub prompt_template: Option<String>,
    /// Optional JSONL file of prior successful judgements to seed before
    /// collecting new ones.
    pub load_judgements: Option<PathBuf>,
    /// Skip endpoint probing before sending ranking requests.
    pub skip_probe: bool,
    /// Optional JSONL file used to cache and record endpoint probes when
    /// `skip_probe` is `false` (pass `Some(probe::probes_path()?)` for the CLI
    /// default location). Defaults to `None` (each call probes judges fresh in
    /// memory with no disk reads or writes; pass a cache path or set
    /// `skip_probe: true` to avoid re-probing across calls).
    pub probe_records_path: Option<PathBuf>,
    /// Record the interim ranking after every refit into
    /// [`RankingOutput::interim_rankings`]. Forces an interim scoring pass
    /// after each refit even for uniform runs. Defaults to `false`.
    pub emit_interim_rankings: bool,
}

/// Validated, probed, and seeded run state ready to execute its refit loop.
/// Built by [`prepare`] or [`prepare_request`], so callers (like the CLI) can
/// install cancellation handlers only once setup, item loading, and endpoint
/// probing have finished.
pub struct PreparedRun {
    resolved: ResolvedConfig,
    setup: RunSetup,
}

fn judgement_noun(lineup_size: usize) -> &'static str {
    if lineup_size >= 3 {
        "lineup judgements"
    } else {
        "judgements"
    }
}

/// Validate config, load items, probe judges, open save files, and seed any
/// prior judgements. No ranking LLM requests are sent until [`PreparedRun::run`].
pub async fn prepare(args: RankArgs, reporter: Arc<dyn Reporter>) -> crate::Result<PreparedRun> {
    let (config_path, cfg) = config::load_config(args.config.as_deref())?;
    let resolved = resolve_config(&args.cfg, &cfg, reporter.as_ref())?;
    let judgements_per_item = resolve_judgements_per_item(&args.cfg, &cfg, reporter.as_ref())?;
    let judges = resolve_judges(
        &args.cfg,
        &cfg,
        Some(&config_path),
        resolved.deliberation_enabled,
        resolved.lineup_size,
        reporter.as_ref(),
    )?;
    let (titles, texts) = load_items(&args, reporter.as_ref())?;
    let criteria: Vec<String> = if let Some(ref path) = args.criterion_file {
        let content = std::fs::read_to_string(path)
            .map_err(|e| Error::Io(format!("Failed to read criterion file {}: {e}", path.display())))?;
        let parts = parse_criteria(&content);
        if parts.is_empty() {
            return Err(Error::Input(format!("No criteria found in {}", path.display())));
        }
        parts
    } else {
        let criterion = args
            .criterion
            .as_deref()
            .ok_or_else(|| Error::Config("Either --criterion or --criterion-file is required".into()))?
            .trim();
        if criterion.is_empty() {
            return Err(Error::Input("Criterion cannot be empty".into()));
        }
        vec![criterion.to_string()]
    };
    let probe_records_path = if args.skip_probe {
        None
    } else {
        Some(crate::probe::probes_path()?)
    };
    let inputs = SetupInputs {
        judges,
        titles,
        texts,
        criteria,
        load_judgements: args.load_judgements,
        skip_probe: args.skip_probe,
        probe_records_path,
    };
    let noun = judgement_noun(resolved.lineup_size);
    let setup = setup_run(inputs, &resolved, judgements_per_item, noun, reporter).await?;
    Ok(PreparedRun { resolved, setup })
}

/// Programmatic equivalent of [`prepare`]: takes in-memory items, criteria, and
/// [`config::NanojudgeConfig`] directly without reading `stdin` or a config file.
pub async fn prepare_request(
    req: RankRequest,
    reporter: Arc<dyn Reporter>,
) -> crate::Result<PreparedRun> {
    let cli = ConfigArgs {
        api_key: req.api_key,
        emit_interim_rankings: Some(req.emit_interim_rankings),
        ..Default::default()
    };
    let resolved = resolve_config_with_template(
        &cli,
        &req.config,
        req.prompt_template.as_deref(),
        reporter.as_ref(),
    )?;
    let judgements_per_item = resolve_judgements_per_item(&cli, &req.config, reporter.as_ref())?;
    let judges = resolve_judges(
        &cli,
        &req.config,
        None,
        resolved.deliberation_enabled,
        resolved.lineup_size,
        reporter.as_ref(),
    )?;
    let (titles, texts) = validate_items(req.items)?;
    if req.criteria.is_empty() {
        return Err(Error::Config("At least one criterion is required".into()));
    }
    let mut criteria = Vec::with_capacity(req.criteria.len());
    for c in req.criteria {
        let trimmed = c.trim();
        if trimmed.is_empty() {
            return Err(Error::Input("Criterion cannot be empty".into()));
        }
        criteria.push(trimmed.to_string());
    }
    let inputs = SetupInputs {
        judges,
        titles,
        texts,
        criteria,
        load_judgements: req.load_judgements,
        skip_probe: req.skip_probe,
        probe_records_path: req.probe_records_path,
    };
    let noun = judgement_noun(resolved.lineup_size);
    let setup = setup_run(inputs, &resolved, judgements_per_item, noun, reporter).await?;
    Ok(PreparedRun { resolved, setup })
}

pub async fn run(
    args: RankArgs,
    cancelled: Arc<AtomicBool>,
    reporter: Arc<dyn Reporter>,
) -> crate::Result<RankingOutput> {
    prepare(args, reporter).await?.run(cancelled).await
}

/// Programmatic equivalent of [`run`].
pub async fn run_request(
    req: RankRequest,
    cancelled: Arc<AtomicBool>,
    reporter: Arc<dyn Reporter>,
) -> crate::Result<RankingOutput> {
    prepare_request(req, reporter).await?.run(cancelled).await
}

impl PreparedRun {
    /// Output format resolved from CLI flags, config file, and terminal detection.
    pub fn output_format(&self) -> OutputFormat {
        self.resolved.output_format
    }

    pub async fn run(self, cancelled: Arc<AtomicBool>) -> crate::Result<RankingOutput> {
        let PreparedRun { resolved, setup } = self;
        if resolved.lineup_size >= 3 {
            run_lineup_judgements(resolved, setup, cancelled).await
        } else {
            run_pairwise_judgements(resolved, setup, cancelled).await
        }
    }
}

async fn run_pairwise_judgements(
    resolved: ResolvedConfig,
    setup: RunSetup,
    cancelled: Arc<AtomicBool>,
) -> crate::Result<RankingOutput> {
    let RunSetup {
        judges,
        logprobs_mode,
        titles,
        texts,
        text_hashes,
        item_ids,
        budget,
        judgements_per_refit,
        judge_ids,
        judge_info,
        judge_llm_configs,
        normalized_weights,
        judge_min_logprob_coverages,
        judge_verdict_temperatures,
        criteria,
        template,
        client,
        mut save_file,
        mut failures_file,
        mut engine,
        loaded_judgements,
        loaded_reuse,
        interim_scoring_options,
        judge_display_names,
        judge_models,
        judge_endpoints,
        judge_reasoning_efforts,
        reporter,
    } = setup;

    let save_prompt_text = save_file.is_some() && resolved.save_prompt_text;
    let save_response_text = resolved.save_response_text;
    let save_reasoning_text = resolved.save_reasoning_text;
    let deliberation_length = Arc::new(resolved.deliberation_length.clone());
    let criterion_ids: Vec<u64> = criteria.iter().map(|c| criterion_hash(c)).collect();
    let criteria = Arc::new(criteria);
    let max_retries = resolved.retries;
    let has_failures_file = failures_file.is_some();

    let mut total_judgements: usize = 0;
    let mut total_retries: usize = 0;
    let mut failed_requests: usize = 0;
    let mut failed_parse: usize = 0;
    let mut first_request_error: Option<String> = None;
    let mut judge_stats: Vec<JudgeStats> = (0..judges.len()).map(|_| JudgeStats::default()).collect();

    let mut cumulative_judge_pairs: Vec<usize> = vec![0; judges.len()];
    let mut cumulative_criterion_pairs: Vec<usize> = vec![0; criteria.len()];
    let mut cumulative_total_pairs: usize = 0;
    let mut judge_assign_rng = seed::make_rng(resolved.seed, seed::SUBSYSTEM_JUDGE_ASSIGN);
    let mut jitter_rng = seed::make_rng(resolved.seed, seed::SUBSYSTEM_TEMP_JITTER);

    // When --emit-interim-rankings is set, record (cumulative judgements, ranked
    // names) after each refit so the benchmark can plot convergence by refit.
    let mut interim_rankings: Vec<(usize, Vec<String>)> = Vec::new();
    let mut early_stop = prime_from_seed(
        &mut engine, &item_ids, &interim_scoring_options, &judge_info, &resolved, reporter.as_ref(),
    );
    let reusing: Vec<bool> = judges.iter().map(|j| reuses_results(j, resolved.deliberation_enabled, resolved.lineup_size)).collect();
    let reuse_cache = Arc::new(std::sync::Mutex::new(seed_reuse_cache(loaded_reuse, loaded_pair_result)));
    let mut reused_judgements = 0usize;
    let mut refits_run = 0usize;
    let mut judgements_done = 0usize;

    while !early_stop && judgements_done < budget {
        if cancelled.load(Ordering::Relaxed) {
            break;
        }
        refits_run += 1;

        let judgements_before_refit = judgements_per_refit.min(budget - judgements_done);

        if resolved.verbose {
            reporter.line(&format!(
                "Refit {}: collecting {} pairs ({}/{})",
                refits_run, judgements_before_refit, judgements_done, budget,
            ));
        }

        cumulative_total_pairs += judgements_before_refit;
        let pair_assignments = assign_judgements_to_judges(
            judgements_before_refit,
            &normalized_weights,
            &mut cumulative_judge_pairs,
            cumulative_total_pairs,
            &mut judge_assign_rng,
        );
        let criterion_weights: Vec<f64> = vec![1.0 / criteria.len() as f64; criteria.len()];
        let criterion_assignments = assign_judgements_to_judges(
            judgements_before_refit,
            &criterion_weights,
            &mut cumulative_criterion_pairs,
            cumulative_total_pairs,
            &mut judge_assign_rng,
        );
        let slots: Vec<JudgementSlot> = pair_assignments
            .iter()
            .zip(&criterion_assignments)
            .map(|(&j, &c)| JudgementSlot {
                judge_id: judge_ids[j],
                criterion_id: criterion_ids[c],
            })
            .collect();
        let pairs = engine.generate_pairs_for_slots(&slots);
        let collection_start = std::time::Instant::now();

        let precomputed_temperatures: Vec<f64> = pairs.iter().enumerate().map(|(pair_idx, _)| {
            let judge_idx = pair_assignments[pair_idx];
            let base = judges[judge_idx].temperature;
            let jitter = judges[judge_idx].temperature_jitter;
            crate::llm::jittered_temperature(base, jitter, &mut jitter_rng)
        }).collect();

        let mut judge_queues: Vec<std::collections::VecDeque<(PairJob, tokio::sync::oneshot::Sender<PairOut>)>> =
            (0..judges.len()).map(|_| std::collections::VecDeque::new()).collect();
        let mut receivers: Vec<PairReceiver> = Vec::with_capacity(pairs.len());

        for (pair_idx, &(id_a, id_b)) in pairs.iter().enumerate() {
            let judge_idx = pair_assignments[pair_idx];
            let (tx, rx) = tokio::sync::oneshot::channel();
            judge_queues[judge_idx].push_back((
                PairJob {
                    id_a,
                    id_b,
                    criterion_idx: criterion_assignments[pair_idx],
                    temperature: precomputed_temperatures[pair_idx],
                },
                tx,
            ));
            receivers.push((rx, judge_idx, id_a, id_b));
        }

        let judge_queues: Vec<Arc<std::sync::Mutex<std::collections::VecDeque<_>>>> =
            judge_queues.into_iter().map(|q| Arc::new(std::sync::Mutex::new(q))).collect();
        let fatal = Arc::new(FatalSlot::new());
        // Spawn only `concurrency` workers per judge (bounded by assigned work)
        // so prompts and in-flight state stay O(concurrency) even on 100k+ item
        // batches. `JoinSet` aborts all workers automatically on drop.
        let mut judge_workers: Vec<tokio::task::JoinSet<()>> = (0..judges.len())
            .map(|_| tokio::task::JoinSet::new())
            .collect();

        for (judge_idx, judge) in judges.iter().enumerate() {
            let queue_len = judge_queues[judge_idx].lock().unwrap().len();
            let worker_count = judge.concurrency.min(queue_len);
            for _ in 0..worker_count {
                let queue = judge_queues[judge_idx].clone();
                let client = client.clone();
                let mut llm_config = (*judge_llm_configs[judge_idx]).clone();
                let titles = titles.clone();
                let texts = texts.clone();
                let template = template.clone();
                let criteria = criteria.clone();
                let deliberation_length = deliberation_length.clone();
                let min_logprob_coverage = judge_min_logprob_coverages[judge_idx];
                let deliberation_enabled = resolved.deliberation_enabled;
                let assigned_judge_id = judge_ids[judge_idx];
                let judge_name = judge_display_names[judge_idx].clone();
                let reuse_enabled = reusing[judge_idx];
                let reuse_cache = reuse_cache.clone();
                let verbose = resolved.verbose;
                let fatal_task = fatal.clone();
                let reporter_task = reporter.clone();

                judge_workers[judge_idx].spawn(async move {
                    loop {
                        if fatal_task.get().is_some() {
                            break;
                        }
                        let next_job = queue
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .pop_front();
                        let Some((job, tx)) = next_job else {
                            break;
                        };
                        let (a, b) = (job.id_a as usize, job.id_b as usize);
                        let prompt = build_prompt(
                            &template,
                            &criteria[job.criterion_idx],
                            &texts[a],
                            &texts[b],
                            &titles[a],
                            &titles[b],
                            &deliberation_length,
                        );
                        let hash = prompt_hash(&prompt);
                        let cell = reuse_enabled.then(|| {
                            reuse_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .entry((judge_idx, hash))
                                .or_default()
                                .clone()
                        });
                        llm_config.temperature = job.temperature;
                        let has_verdict = |r: &PairJudgementResult| r.parse_result.category_probs.is_some();
                        let result = judge_or_reuse(cell, has_verdict, || {
                            let client = &client;
                            let llm_config = &llm_config;
                            let prompt = &prompt;
                            let title_a = &titles[a];
                            let title_b = &titles[b];
                            let judge_name = &judge_name;
                            let reporter_ref = reporter_task.as_ref();
                            let temperature = job.temperature;
                            async move {
                                let result = judge_pair(
                                    client,
                                    llm_config,
                                    prompt,
                                    title_a,
                                    title_b,
                                    min_logprob_coverage,
                                    deliberation_enabled,
                                    max_retries,
                                    verbose,
                                    judge_name,
                                    reporter_ref,
                                )
                                .await?;
                                Ok(Judged { result, temperature })
                            }
                        })
                        .await;
                        if let Err(JudgementError::Fatal(ref msg)) = result {
                            fatal_task.set(msg.clone());
                        }
                        let saved_prompt = match &result {
                            Ok((judged, _)) if has_verdict(&judged.result) => save_prompt_text.then_some(prompt),
                            Ok(_) => has_failures_file.then_some(prompt),
                            Err(_) => None,
                        };
                        let _ = tx.send((
                            result,
                            hash,
                            saved_prompt,
                            assigned_judge_id,
                            judge_idx,
                            std::time::Instant::now(),
                        ));
                    }
                });
            }
        }

        let mut refit_results: Vec<Edge> = Vec::new();
        let mut refit_failed_pairs: Vec<((i64, i64), JudgementSlot)> = Vec::new();
        let mut refit_failed_requests: usize = 0;
        let mut refit_failed_parse: usize = 0;
        let mut refit_first_error: Option<String> = None;
        let mut judge_last_finish: Vec<Option<std::time::Instant>> = vec![None; judges.len()];
        let mut judge_aborted: Vec<usize> = vec![0; judges.len()];
        let mut workers_aborted = false;

        for (pair_result_idx, (rx, handle_judge_idx, id1, id2)) in receivers.into_iter().enumerate() {
            if let Some(msg) = fatal.get() {
                return Err(Error::Endpoint(msg));
            }
            // Once cancelled, every uncollected request is aborted, including
            // ones that have already finished. Harvesting finished results
            // would keep only the fast responses from the tail of the batch,
            // which selects on response length and judge speed and can bias
            // the fit. Dropping the whole tail keeps the collected set an
            // unbiased spawn-order prefix.
            if cancelled.load(Ordering::Relaxed) {
                if !workers_aborted {
                    for w in &mut judge_workers {
                        w.abort_all();
                    }
                    workers_aborted = true;
                }
                judge_aborted[handle_judge_idx] += 1;
                continue;
            }
            let cancelled_ref = &cancelled;
            let result = tokio::select! {
                r = rx => r,
                msg = fatal.wait() => return Err(Error::Endpoint(msg)),
                _ = async { while !cancelled_ref.load(Ordering::Relaxed) { tokio::time::sleep(std::time::Duration::from_millis(50)).await; } } => {
                    for w in &mut judge_workers {
                        w.abort_all();
                    }
                    workers_aborted = true;
                    judge_aborted[handle_judge_idx] += 1;
                    continue;
                }
            };
            match result {
                Ok((Ok((judged, reused)), hash, saved_prompt, assigned_judge_id, judge_idx, finished_at)) => {
                    let result = &judged.result;
                    let actual_temperature = judged.temperature;
                    let criterion = &criteria[criterion_assignments[pair_result_idx]];
                    // Track latest finish time per judge before this refit.
                    let entry = &mut judge_last_finish[judge_idx];
                    if entry.is_none() || finished_at > entry.unwrap() {
                        *entry = Some(finished_at);
                    }
                    // A reused judgement sent no request, so it adds no retries,
                    // responses or tokens.
                    if reused {
                        reused_judgements += 1;
                    } else {
                        total_retries += result.retries_used;
                        judge_stats[judge_idx].total_responses += 1;
                        if result.hit_max_tokens {
                            judge_stats[judge_idx].max_tokens_hits += 1;
                        }
                        if let Some(usage) = &result.usage {
                            judge_stats[judge_idx].input_tokens += usage.prompt_tokens;
                            judge_stats[judge_idx].output_tokens += usage.completion_tokens;
                        }
                    }
                    if let Some(category_probs) = result.parse_result.category_probs {
                        if let Some(ref mut writer) = save_file {
                            let mut line = serde_json::json!({
                                "refit": refits_run,
                                "item1": titles[id1 as usize],
                                "item2": titles[id2 as usize],
                                "item1_text_hash": text_hashes[id1 as usize],
                                "item2_text_hash": text_hashes[id2 as usize],
                                "category_probs": category_probs,
                                "judge_model": judge_models[judge_idx],
                                "judge_endpoint": judge_endpoints[judge_idx],
                                "temperature": actual_temperature,
                                "deliberation": resolved.deliberation_enabled,
                                "reasoning_effort": judge_reasoning_efforts[judge_idx],
                                "provider": judges[judge_idx].provider,
                                "chat_template_kwargs": judges[judge_idx].chat_template_kwargs,
                                "criterion": criterion,
                                "prompt_hash": format!("{:016x}", hash),
                                "logprobs": logprobs_mode,
                                "retries_used": if reused { 0 } else { result.retries_used },
                                "hit_max_tokens": result.hit_max_tokens,
                                "reused": reused,
                            });
                            if let Some(logprob_coverage) = result.parse_result.logprob_coverage {
                                line["logprob_coverage"] = serde_json::json!(logprob_coverage);
                            }
                            if let (false, Some(usage)) = (reused, &result.usage) {
                                line["usage"] = usage.to_json();
                            }
                            if let Some(prompt_text) = saved_prompt {
                                line["prompt"] = serde_json::json!(prompt_text);
                            }
                            if save_response_text {
                                line["response"] = serde_json::json!(result.response_text);
                            }
                            if save_reasoning_text {
                                line["reasoning"] = serde_json::json!(result.reasoning_text);
                            }
                            writer.append(&line)?;
                        }

                        // The raw distribution is what went to the JSONL above;
                        // the tempered one is what the scoring engine sees.
                        let criterion_id = criterion_ids[criterion_assignments[pair_result_idx]];
                        refit_results.push(
                            Edge::new(
                                id1,
                                id2,
                                temper_verdict(category_probs, judge_verdict_temperatures[judge_idx]),
                                assigned_judge_id,
                            )
                            .with_criterion(criterion_id),
                        );
                    } else {
                        failed_parse += 1;
                        refit_failed_parse += 1;
                        if let Some(ref mut writer) = failures_file {
                            let mut line = serde_json::json!({
                                "refit": refits_run,
                                "item1": titles[id1 as usize],
                                "item2": titles[id2 as usize],
                                "item1_text_hash": text_hashes[id1 as usize],
                                "item2_text_hash": text_hashes[id2 as usize],
                                "judge_model": judge_models[judge_idx],
                                "judge_endpoint": judge_endpoints[judge_idx],
                                "temperature": actual_temperature,
                                "deliberation": resolved.deliberation_enabled,
                                "reasoning_effort": judge_reasoning_efforts[judge_idx],
                                "provider": judges[judge_idx].provider,
                                "chat_template_kwargs": judges[judge_idx].chat_template_kwargs,
                                "criterion": criterion,
                                "prompt_hash": format!("{:016x}", hash),
                                "logprobs": logprobs_mode,
                                "retries_used": result.retries_used,
                                "hit_max_tokens": result.hit_max_tokens,
                                "prompt": saved_prompt.expect("failure prompt must be kept when failures_file is set"),
                                "response": result.response_text,
                                "reasoning": result.reasoning_text,
                            });
                            if let Some(ref usage) = result.usage {
                                line["usage"] = usage.to_json();
                            }
                            writer.append(&line)?;
                        }
                        if resolved.verbose {
                            if judges.len() > 1 {
                                reporter.line(&format!(
                                    "  Warning: unparseable response for {} vs {} [{}], skipping",
                                    titles[id1 as usize],
                                    titles[id2 as usize],
                                    judge_display_names[judge_idx],
                                ));
                            } else {
                                reporter.line(&format!(
                                    "  Warning: unparseable response for {} vs {}, skipping",
                                    titles[id1 as usize],
                                    titles[id2 as usize],
                                ));
                            }
                        }
                        refit_failed_pairs.push((
                            (id1, id2),
                            JudgementSlot {
                                judge_id: assigned_judge_id,
                                criterion_id: criterion_ids[criterion_assignments[pair_result_idx]],
                            },
                        ));
                    }
                }
                Ok((Err(JudgementError::Fatal(msg)), ..)) => {
                    return Err(Error::Endpoint(msg));
                }
                Ok((Err(JudgementError::Failed { message: e, retries_used }), _hash, _saved_prompt, assigned_judge_id, judge_idx, finished_at)) => {
                    let entry = &mut judge_last_finish[judge_idx];
                    if entry.is_none() || finished_at > entry.unwrap() {
                        *entry = Some(finished_at);
                    }
                    total_retries += retries_used;
                    failed_requests += 1;
                    refit_failed_requests += 1;
                    refit_failed_pairs.push((
                        (id1, id2),
                        JudgementSlot {
                            judge_id: assigned_judge_id,
                            criterion_id: criterion_ids[criterion_assignments[pair_result_idx]],
                        },
                    ));
                    if refit_first_error.is_none() || first_request_error.is_none() {
                        let formatted = format!("[{}] {e}", judge_display_names[judge_idx]);
                        if refit_first_error.is_none() {
                            refit_first_error = Some(formatted.clone());
                        }
                        if first_request_error.is_none() {
                            first_request_error = Some(formatted);
                        }
                    }
                    if resolved.verbose {
                        reporter.line(&format!(
                            "  Error [{}]: {e}",
                            judge_display_names[judge_idx],
                        ));
                    }
                }
                Err(_) => {
                    propagate_worker_panic(
                        &mut judge_workers[handle_judge_idx],
                        &judge_queues[handle_judge_idx],
                    )
                    .await
                }
            }
        }

        if cancelled.load(Ordering::Relaxed) {
            // Print which judges had in-flight requests when cancelled
            for (i, judge) in judges.iter().enumerate() {
                if judge_aborted[i] > 0 {
                    reporter.line(&format!(
                        "  {} had {} in-flight requests",
                        judge.display_name, judge_aborted[i]
                    ));
                }
            }
            // Keep the judgements collected before the interrupt: they are
            // already in the JSONL, and they form a spawn-order prefix of the
            // batch, so keeping them adds no speed-selected data. Aborted
            // requests were never attempted, so they do not count toward the
            // "X of Y succeeded" denominator. Per-judge wall-time stats are
            // skipped: a partial collection is not comparable to a full one.
            let aborted: usize = judge_aborted.iter().sum();
            total_judgements += refit_results.len();
            judgements_done += pairs.len() - aborted;
            engine.record_edges(&refit_results);
            for &((a, b), jid) in &refit_failed_pairs {
                engine.record_failed_judgement(&[a, b], jid);
            }
            break;
        }

        for (j, finish) in judge_last_finish.iter().enumerate() {
            if let Some(t) = finish {
                judge_stats[j].wall_time_sum += t.duration_since(collection_start).as_secs_f64();
                judge_stats[j].collection_count += 1;
            }
        }

        total_judgements += refit_results.len();
        judgements_done += pairs.len();

        let failed_before_refit = pairs.len() - refit_results.len();
        if resolved.verbose {
            reporter.line(&format!(
                "  Completed: {} successful, {} failed",
                refit_results.len(),
                failed_before_refit,
            ));
        }

        if failed_before_refit == pairs.len() && !pairs.is_empty() {
            let detail = format_failure_breakdown(
                refit_failed_requests,
                refit_failed_parse,
                refit_first_error.as_deref(),
            );
            reporter.line(&format!(
                "Warning: all {} judgements before refit {} failed{detail}.",
                pairs.len(),
                refits_run,
            ));
        }

        engine.record_edges(&refit_results);
        for &((a, b), jid) in &refit_failed_pairs {
            engine.record_failed_judgement(&[a, b], jid);
        }

        if !refit_results.is_empty() {
            early_stop = refit_interim_scoring(
                &mut engine, &item_ids, &interim_scoring_options, &judge_info, &resolved,
                &titles, &mut interim_rankings, refits_run, total_judgements, loaded_judgements,
                reporter.as_ref(),
            );
            if early_stop {
                break;
            }
        }
    }

    finish_run(
        &resolved, "judgements", &judges, &judge_info, &item_ids, &titles, &text_hashes, &engine,
        RunTotals { total_judgements, loaded_judgements, judgements_done, reused_judgements, total_retries, failed_requests, failed_parse, first_request_error, judge_stats },
        early_stop, cancelled.load(Ordering::Relaxed), interim_rankings, reporter.as_ref(),
    )
}

/// Lineup acquisition loop. Selects lineups, asks each judge to rank
/// them, decomposes each ranking into one edge per pair in the lineup,
/// and feeds those to the same scoring engine the pairwise path uses.
/// `total_judgements` here counts LLM calls (lineups), so accuracy-per-call is
/// directly comparable to pairwise; each call contributes up to k(k-1)/2 edges
/// to the fit, for a lineup of k items.
async fn run_lineup_judgements(
    resolved: ResolvedConfig,
    setup: RunSetup,
    cancelled: Arc<AtomicBool>,
) -> crate::Result<RankingOutput> {
    let resolved = &resolved;
    let RunSetup {
        judges,
        logprobs_mode,
        titles,
        texts,
        text_hashes,
        item_ids,
        budget,
        judgements_per_refit,
        judge_ids,
        judge_info,
        judge_llm_configs,
        normalized_weights,
        judge_min_logprob_coverages,
        judge_verdict_temperatures,
        criteria,
        template,
        client,
        mut save_file,
        mut failures_file,
        mut engine,
        loaded_judgements,
        loaded_reuse,
        interim_scoring_options,
        judge_display_names,
        judge_models,
        judge_endpoints,
        judge_reasoning_efforts,
        reporter,
    } = setup;

    let lineup_size = resolved.lineup_size;
    let save_prompt_text = save_file.is_some() && resolved.save_prompt_text;
    let save_response_text = resolved.save_response_text;
    let save_reasoning_text = resolved.save_reasoning_text;
    let deliberation_length = Arc::new(resolved.deliberation_length.clone());
    let criterion_ids: Vec<u64> = criteria.iter().map(|c| criterion_hash(c)).collect();
    let criteria = Arc::new(criteria);
    let max_retries = resolved.retries;
    let has_failures_file = failures_file.is_some();

    // total_judgements counts LLM calls (successfully-parsed lineups).
    let mut total_judgements: usize = 0;
    let mut total_retries: usize = 0;
    let mut failed_requests: usize = 0;
    let mut failed_parse: usize = 0;
    let mut first_request_error: Option<String> = None;
    let mut judge_stats: Vec<JudgeStats> = (0..judges.len()).map(|_| JudgeStats::default()).collect();

    let mut cumulative_judge_pairs: Vec<usize> = vec![0; judges.len()];
    let mut cumulative_criterion_pairs: Vec<usize> = vec![0; criteria.len()];
    let mut cumulative_total_pairs: usize = 0;
    let mut judge_assign_rng = seed::make_rng(resolved.seed, seed::SUBSYSTEM_JUDGE_ASSIGN);
    let mut jitter_rng = seed::make_rng(resolved.seed, seed::SUBSYSTEM_TEMP_JITTER);
    // RNG for shuffling each lineup into random presentation slots (A/B/C/...).
    // Combined with the engine's per-slot bias correction, this both keeps slot
    // placement unbiased and lets the bias be estimated out.
    let mut slot_rng = seed::make_rng(resolved.seed, seed::SUBSYSTEM_EDGE_ORIENTATION);

    let mut interim_rankings: Vec<(usize, Vec<String>)> = Vec::new();
    let mut early_stop = prime_from_seed(
        &mut engine, &item_ids, &interim_scoring_options, &judge_info, resolved, reporter.as_ref(),
    );
    let reusing: Vec<bool> = judges.iter().map(|j| reuses_results(j, resolved.deliberation_enabled, lineup_size)).collect();
    let reuse_cache = Arc::new(std::sync::Mutex::new(seed_reuse_cache(loaded_reuse, loaded_lineup_result)));
    let mut reused_judgements = 0usize;
    let mut refits_run = 0usize;
    let mut judgements_done = 0usize;

    while !early_stop && judgements_done < budget {
        if cancelled.load(Ordering::Relaxed) {
            break;
        }
        refits_run += 1;

        let judgements_before_refit = judgements_per_refit.min(budget - judgements_done);

        if resolved.verbose {
            reporter.line(&format!(
                "Refit {}: collecting {} lineups ({}/{})",
                refits_run, judgements_before_refit, judgements_done, budget,
            ));
        }

        let effective_dist = engine.effective_distribution();
        cumulative_total_pairs += judgements_before_refit;
        let judge_assignments = assign_judgements_to_judges(
            judgements_before_refit, &normalized_weights, &mut cumulative_judge_pairs,
            cumulative_total_pairs, &mut judge_assign_rng,
        );
        let criterion_weights: Vec<f64> = vec![1.0 / criteria.len() as f64; criteria.len()];
        let criterion_assignments = assign_judgements_to_judges(
            judgements_before_refit, &criterion_weights, &mut cumulative_criterion_pairs,
            cumulative_total_pairs, &mut judge_assign_rng,
        );
        let slots: Vec<JudgementSlot> = judge_assignments
            .iter()
            .zip(&criterion_assignments)
            .map(|(&j, &c)| JudgementSlot {
                judge_id: judge_ids[j],
                criterion_id: criterion_ids[c],
            })
            .collect();
        let mut lineups = engine.generate_lineups_for_slots(&slots, lineup_size);
        let lineups_count = lineups.len();
        let collection_start = std::time::Instant::now();

        // Uniform lineups arrive in rating/window order, so shuffle into random
        // presentation slots (A/B/C/...). Top-heavy D-opt lineups already arrive
        // in slot-balanced, per-slot repeat-avoiding presentation order and are
        // kept verbatim.
        if matches!(effective_dist, JudgementDistribution::Uniform) {
            for lineup in &mut lineups {
                lineup.shuffle(&mut slot_rng);
            }
        }

        let precomputed_temperatures: Vec<f64> = (0..lineups_count).map(|idx| {
            let judge_idx = judge_assignments[idx];
            let base = judges[judge_idx].temperature;
            let jitter = judges[judge_idx].temperature_jitter;
            crate::llm::jittered_temperature(base, jitter, &mut jitter_rng)
        }).collect();

        let mut judge_queues: Vec<std::collections::VecDeque<(LineupJob, tokio::sync::oneshot::Sender<LineupOut>)>> =
            (0..judges.len()).map(|_| std::collections::VecDeque::new()).collect();
        let mut receivers: Vec<LineupReceiver> = Vec::with_capacity(lineups.len());

        for (lineup_idx, slot_ids) in lineups.into_iter().enumerate() {
            let judge_idx = judge_assignments[lineup_idx];
            let (tx, rx) = tokio::sync::oneshot::channel();
            judge_queues[judge_idx].push_back((
                LineupJob {
                    slot_ids: slot_ids.clone(),
                    criterion_idx: criterion_assignments[lineup_idx],
                    temperature: precomputed_temperatures[lineup_idx],
                },
                tx,
            ));
            receivers.push((rx, judge_idx, slot_ids));
        }

        let judge_queues: Vec<Arc<std::sync::Mutex<std::collections::VecDeque<_>>>> =
            judge_queues.into_iter().map(|q| Arc::new(std::sync::Mutex::new(q))).collect();
        let fatal = Arc::new(FatalSlot::new());
        let mut judge_workers: Vec<tokio::task::JoinSet<()>> = (0..judges.len())
            .map(|_| tokio::task::JoinSet::new())
            .collect();

        for (judge_idx, judge) in judges.iter().enumerate() {
            let queue_len = judge_queues[judge_idx].lock().unwrap().len();
            let worker_count = judge.concurrency.min(queue_len);
            for _ in 0..worker_count {
                let queue = judge_queues[judge_idx].clone();
                let client = client.clone();
                let mut llm_config = (*judge_llm_configs[judge_idx]).clone();
                let texts = texts.clone();
                let template = template.clone();
                let criteria = criteria.clone();
                let deliberation_length = deliberation_length.clone();
                let min_logprob_coverage = judge_min_logprob_coverages[judge_idx];
                let assigned_judge_id = judge_ids[judge_idx];
                let judge_name = judge_display_names[judge_idx].clone();
                let reuse_enabled = reusing[judge_idx];
                let reuse_cache = reuse_cache.clone();
                let verbose = resolved.verbose;
                let fatal_task = fatal.clone();
                let reporter_task = reporter.clone();

                judge_workers[judge_idx].spawn(async move {
                    loop {
                        if fatal_task.get().is_some() {
                            break;
                        }
                        let next_job = queue
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .pop_front();
                        let Some((job, tx)) = next_job else {
                            break;
                        };
                        let option_texts: Vec<&str> =
                            job.slot_ids.iter().map(|&id| texts[id as usize].as_str()).collect();
                        let prompt = build_lineup_prompt(
                            &template,
                            &criteria[job.criterion_idx],
                            &option_texts,
                            &deliberation_length,
                        );
                        let hash = prompt_hash(&prompt);
                        let cell = reuse_enabled.then(|| {
                            reuse_cache
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .entry((judge_idx, hash))
                                .or_default()
                                .clone()
                        });
                        llm_config.temperature = job.temperature;
                        let has_verdict = |r: &LineupJudgementResult| r.verdict.is_some();
                        let result = judge_or_reuse(cell, has_verdict, || {
                            let client = &client;
                            let llm_config = &llm_config;
                            let prompt = &prompt;
                            let judge_name = &judge_name;
                            let reporter_ref = reporter_task.as_ref();
                            let temperature = job.temperature;
                            async move {
                                let result = judge_lineup(
                                    client,
                                    llm_config,
                                    prompt,
                                    lineup_size,
                                    min_logprob_coverage,
                                    max_retries,
                                    verbose,
                                    judge_name,
                                    reporter_ref,
                                )
                                .await?;
                                Ok(Judged { result, temperature })
                            }
                        })
                        .await;
                        if let Err(JudgementError::Fatal(ref msg)) = result {
                            fatal_task.set(msg.clone());
                        }
                        let saved_prompt = match &result {
                            Ok((judged, _)) if has_verdict(&judged.result) => save_prompt_text.then_some(prompt),
                            Ok(_) => has_failures_file.then_some(prompt),
                            Err(_) => None,
                        };
                        let _ = tx.send((
                            result,
                            hash,
                            saved_prompt,
                            assigned_judge_id,
                            judge_idx,
                            std::time::Instant::now(),
                        ));
                    }
                });
            }
        }

        let mut refit_results: Vec<Edge> = Vec::new();
        let mut refit_lineups: Vec<(Vec<i64>, JudgementSlot)> = Vec::new();
        let mut refit_failed_lineups: Vec<(Vec<i64>, JudgementSlot)> = Vec::new();
        let mut calls_before_refit: usize = 0;
        let mut refit_failed_requests: usize = 0;
        let mut refit_failed_parse: usize = 0;
        let mut refit_first_error: Option<String> = None;
        let mut judge_last_finish: Vec<Option<std::time::Instant>> = vec![None; judges.len()];
        let mut judge_aborted: Vec<usize> = vec![0; judges.len()];
        let mut workers_aborted = false;

        for (lineup_result_idx, (rx, handle_judge_idx, slot_ids)) in receivers.into_iter().enumerate() {
            if let Some(msg) = fatal.get() {
                return Err(Error::Endpoint(msg));
            }
            // Once cancelled, every uncollected request is aborted, including
            // ones that have already finished. Harvesting finished results
            // would keep only the fast responses from the tail of the batch,
            // which selects on response length and judge speed and can bias
            // the fit. Dropping the whole tail keeps the collected set an
            // unbiased spawn-order prefix.
            if cancelled.load(Ordering::Relaxed) {
                if !workers_aborted {
                    for w in &mut judge_workers {
                        w.abort_all();
                    }
                    workers_aborted = true;
                }
                judge_aborted[handle_judge_idx] += 1;
                continue;
            }
            let cancelled_ref = &cancelled;
            let result = tokio::select! {
                r = rx => r,
                msg = fatal.wait() => return Err(Error::Endpoint(msg)),
                _ = async { while !cancelled_ref.load(Ordering::Relaxed) { tokio::time::sleep(std::time::Duration::from_millis(50)).await; } } => {
                    for w in &mut judge_workers {
                        w.abort_all();
                    }
                    workers_aborted = true;
                    judge_aborted[handle_judge_idx] += 1;
                    continue;
                }
            };
            match result {
                Ok((Ok((judged, reused)), hash, saved_prompt, assigned_judge_id, judge_idx, finished_at)) => {
                    let tw = &judged.result;
                    let actual_temperature = judged.temperature;
                    let criterion = &criteria[criterion_assignments[lineup_result_idx]];
                    let entry = &mut judge_last_finish[judge_idx];
                    if entry.is_none() || finished_at > entry.unwrap() {
                        *entry = Some(finished_at);
                    }
                    // A reused judgement sent no request, so it adds no retries,
                    // responses or tokens.
                    if reused {
                        reused_judgements += 1;
                    } else {
                        total_retries += tw.retries_used;
                        judge_stats[judge_idx].total_responses += 1;
                        if tw.hit_max_tokens {
                            judge_stats[judge_idx].max_tokens_hits += 1;
                        }
                        if let Some(usage) = &tw.usage {
                            judge_stats[judge_idx].input_tokens += usage.prompt_tokens;
                            judge_stats[judge_idx].output_tokens += usage.completion_tokens;
                        }
                    }
                    if let Some(verdict) = &tw.verdict {
                        calls_before_refit += 1;
                        if let Some(ref mut writer) = save_file {
                            let lineup_titles: Vec<&str> = slot_ids
                                .iter()
                                .map(|&id| titles[id as usize].as_str())
                                .collect();
                            let lineup_hashes: Vec<&str> = slot_ids
                                .iter()
                                .map(|&id| text_hashes[id as usize].as_str())
                                .collect();
                            let mut line = serde_json::json!({
                                "refit": refits_run,
                                "items": lineup_titles,
                                "item_text_hashes": lineup_hashes,
                                "ranking": verdict.ranking,
                                "place_probs": verdict.place_probs,
                                "judge_model": judge_models[judge_idx],
                                "judge_endpoint": judge_endpoints[judge_idx],
                                "temperature": actual_temperature,
                                "deliberation": resolved.deliberation_enabled,
                                "reasoning_effort": judge_reasoning_efforts[judge_idx],
                                "provider": judges[judge_idx].provider,
                                "chat_template_kwargs": judges[judge_idx].chat_template_kwargs,
                                "criterion": criterion,
                                "prompt_hash": format!("{:016x}", hash),
                                "logprobs": logprobs_mode,
                                "retries_used": if reused { 0 } else { tw.retries_used },
                                "hit_max_tokens": tw.hit_max_tokens,
                                "reused": reused,
                            });
                            if let Some(logprob_coverage) = tw.logprob_coverage {
                                line["logprob_coverage"] = serde_json::json!(logprob_coverage);
                            }
                            if let (false, Some(usage)) = (reused, &tw.usage) {
                                line["usage"] = usage.to_json();
                            }
                            if let Some(prompt_text) = saved_prompt {
                                line["prompt"] = serde_json::json!(prompt_text);
                            }
                            if save_response_text {
                                line["response"] = serde_json::json!(tw.response_text);
                            }
                            if save_reasoning_text {
                                line["reasoning"] = serde_json::json!(tw.reasoning_text);
                            }
                            writer.append(&line)?;
                        }

                        // Decomposed edges for engine and scoring.
                        let slot = JudgementSlot {
                            judge_id: assigned_judge_id,
                            criterion_id: criterion_ids[criterion_assignments[lineup_result_idx]],
                        };
                        let mut edges = lineup_verdict_to_edges(
                            &slot_ids,
                            verdict,
                            assigned_judge_id,
                        );
                        for e in &mut edges {
                            e.criterion_id = slot.criterion_id;
                        }
                        temper_edges_in_place(&mut edges, judge_verdict_temperatures[judge_idx]);
                        refit_lineups.push((slot_ids, slot));
                        refit_results.extend(edges);
                    } else {
                        failed_parse += 1;
                        refit_failed_parse += 1;
                        if let Some(ref mut writer) = failures_file {
                            let lineup_titles: Vec<&str> = slot_ids
                                .iter()
                                .map(|&id| titles[id as usize].as_str())
                                .collect();
                            let lineup_hashes: Vec<&str> = slot_ids
                                .iter()
                                .map(|&id| text_hashes[id as usize].as_str())
                                .collect();
                            let mut line = serde_json::json!({
                                "refit": refits_run,
                                "items": lineup_titles,
                                "item_text_hashes": lineup_hashes,
                                "judge_model": judge_models[judge_idx],
                                "judge_endpoint": judge_endpoints[judge_idx],
                                "temperature": actual_temperature,
                                "deliberation": resolved.deliberation_enabled,
                                "reasoning_effort": judge_reasoning_efforts[judge_idx],
                                "provider": judges[judge_idx].provider,
                                "chat_template_kwargs": judges[judge_idx].chat_template_kwargs,
                                "criterion": criterion,
                                "prompt_hash": format!("{:016x}", hash),
                                "logprobs": logprobs_mode,
                                "retries_used": tw.retries_used,
                                "hit_max_tokens": tw.hit_max_tokens,
                                "prompt": saved_prompt.expect("failure prompt must be kept when failures_file is set"),
                                "response": tw.response_text,
                                "reasoning": tw.reasoning_text,
                            });
                            if let Some(ref usage) = tw.usage {
                                line["usage"] = usage.to_json();
                            }
                            writer.append(&line)?;
                        }
                        if resolved.verbose {
                            let lineup_titles: Vec<&str> = slot_ids
                                .iter()
                                .map(|&id| titles[id as usize].as_str())
                                .collect();
                            if judges.len() > 1 {
                                reporter.line(&format!(
                                    "  Warning: unparseable lineup ranking for {} [{}], skipping",
                                    lineup_titles.join(" / "),
                                    judge_display_names[judge_idx],
                                ));
                            } else {
                                reporter.line(&format!(
                                    "  Warning: unparseable lineup ranking for {}, skipping",
                                    lineup_titles.join(" / "),
                                ));
                            }
                        }
                        refit_failed_lineups.push((
                            slot_ids,
                            JudgementSlot {
                                judge_id: assigned_judge_id,
                                criterion_id: criterion_ids[criterion_assignments[lineup_result_idx]],
                            },
                        ));
                    }
                }
                Ok((Err(JudgementError::Fatal(msg)), ..)) => {
                    return Err(Error::Endpoint(msg));
                }
                Ok((Err(JudgementError::Failed { message: e, retries_used }), _hash, _saved_prompt, assigned_judge_id, judge_idx, finished_at)) => {
                    let entry = &mut judge_last_finish[judge_idx];
                    if entry.is_none() || finished_at > entry.unwrap() {
                        *entry = Some(finished_at);
                    }
                    total_retries += retries_used;
                    failed_requests += 1;
                    refit_failed_requests += 1;
                    refit_failed_lineups.push((
                        slot_ids,
                        JudgementSlot {
                            judge_id: assigned_judge_id,
                            criterion_id: criterion_ids[criterion_assignments[lineup_result_idx]],
                        },
                    ));
                    if refit_first_error.is_none() || first_request_error.is_none() {
                        let formatted = format!("[{}] {e}", judge_display_names[judge_idx]);
                        if refit_first_error.is_none() {
                            refit_first_error = Some(formatted.clone());
                        }
                        if first_request_error.is_none() {
                            first_request_error = Some(formatted);
                        }
                    }
                    if resolved.verbose {
                        reporter.line(&format!(
                            "  Error [{}]: {e}",
                            judge_display_names[judge_idx],
                        ));
                    }
                }
                Err(_) => {
                    propagate_worker_panic(
                        &mut judge_workers[handle_judge_idx],
                        &judge_queues[handle_judge_idx],
                    )
                    .await
                }
            }
        }

        if cancelled.load(Ordering::Relaxed) {
            for (i, judge) in judges.iter().enumerate() {
                if judge_aborted[i] > 0 {
                    reporter.line(&format!(
                        "  {} had {} in-flight requests",
                        judge.display_name, judge_aborted[i]
                    ));
                }
            }
            // Keep the judgements collected before the interrupt: they are
            // already in the JSONL, and they form a spawn-order prefix of the
            // batch, so keeping them adds no speed-selected data. Aborted
            // requests were never attempted, so they do not count toward the
            // "X of Y succeeded" denominator. Per-judge wall-time stats are
            // skipped: a partial collection is not comparable to a full one.
            let aborted: usize = judge_aborted.iter().sum();
            total_judgements += calls_before_refit;
            judgements_done += lineups_count - aborted;
            engine.record_edges(&refit_results);
            for (lineup, jid) in &refit_lineups {
                engine.record_lineup(lineup, *jid);
            }
            for (lineup, jid) in &refit_failed_lineups {
                engine.record_failed_judgement(lineup, *jid);
            }
            break;
        }

        for (j, finish) in judge_last_finish.iter().enumerate() {
            if let Some(t) = finish {
                judge_stats[j].wall_time_sum += t.duration_since(collection_start).as_secs_f64();
                judge_stats[j].collection_count += 1;
            }
        }

        total_judgements += calls_before_refit;
        judgements_done += lineups_count;

        if resolved.verbose {
            reporter.line(&format!(
                "  Completed: {} successful, {} failed ({} edges fed)",
                calls_before_refit, lineups_count - calls_before_refit, refit_results.len(),
            ));
        }

        if calls_before_refit == 0 && lineups_count > 0 {
            let detail = format_failure_breakdown(
                refit_failed_requests,
                refit_failed_parse,
                refit_first_error.as_deref(),
            );
            reporter.line(&format!(
                "Warning: all {} lineup judgements before refit {} failed{detail}.",
                lineups_count, refits_run,
            ));
        }

        engine.record_edges(&refit_results);
        for (lineup, jid) in &refit_lineups {
            engine.record_lineup(lineup, *jid);
        }
        for (lineup, jid) in &refit_failed_lineups {
            engine.record_failed_judgement(lineup, *jid);
        }

        if !refit_results.is_empty() {
            early_stop = refit_interim_scoring(
                &mut engine, &item_ids, &interim_scoring_options, &judge_info, resolved,
                &titles, &mut interim_rankings, refits_run, total_judgements, loaded_judgements,
                reporter.as_ref(),
            );
            if early_stop {
                break;
            }
        }
    }

    finish_run(
        resolved, "lineup judgements", &judges, &judge_info, &item_ids, &titles, &text_hashes, &engine,
        RunTotals { total_judgements, loaded_judgements, judgements_done, reused_judgements, total_retries, failed_requests, failed_parse, first_request_error, judge_stats },
        early_stop, cancelled.load(Ordering::Relaxed), interim_rankings, reporter.as_ref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::SilentReporter;
    use std::io::Write;

    #[test]
    fn test_resolve_save_target_bare_filename() {
        // Path::parent() of "x.jsonl" is Some(""), not None. The empty
        // parent must resolve to "." rather than failing the exists check.
        let resolved = resolve_save_target(Path::new("x.jsonl")).unwrap();
        assert_eq!(resolved, SaveTarget::File(PathBuf::from("x.jsonl")));
    }

    #[test]
    fn test_resolve_save_target_explicit_file_in_existing_dir() {
        let dir = std::env::temp_dir();
        let file = dir.join("nanojudge-resolve-save-path-test.jsonl");
        let resolved = resolve_save_target(&file).unwrap();
        assert_eq!(resolved, SaveTarget::File(file));
    }

    #[test]
    fn test_open_save_target_directory_avoids_collision_and_explicit_file_appends() {
        let dir = tempfile::tempdir().unwrap();
        let ts = 1_700_000_000;

        // Directory target with a fixed clock creates two distinct one-line files.
        let t1 = resolve_save_target(dir.path()).unwrap();
        let t2 = resolve_save_target(dir.path()).unwrap();
        let mut w1 = open_save_target(t1, "judgements", ts).unwrap();
        let mut w2 = open_save_target(t2, "judgements", ts).unwrap();
        assert_ne!(w1.path(), w2.path());
        assert_eq!(w1.path().parent(), Some(dir.path()));
        assert_eq!(w2.path().parent(), Some(dir.path()));
        let n1 = w1.path().file_name().unwrap().to_str().unwrap();
        let n2 = w2.path().file_name().unwrap().to_str().unwrap();
        assert_eq!(n1, "judgements-1700000000.jsonl");
        assert_eq!(n2, "judgements-1700000000-2.jsonl");
        w1.append(&serde_json::json!({"run": 1})).unwrap();
        w2.append(&serde_json::json!({"run": 2})).unwrap();
        assert_eq!(std::fs::read_to_string(w1.path()).unwrap().lines().count(), 1);
        assert_eq!(std::fs::read_to_string(w2.path()).unwrap().lines().count(), 1);

        // Explicit file target preserves deliberate appending across runs.
        let explicit = dir.path().join("combined.jsonl");
        let mut e1 = open_save_target(resolve_save_target(&explicit).unwrap(), "judgements", ts).unwrap();
        e1.append(&serde_json::json!({"run": 1})).unwrap();
        drop(e1);
        let mut e2 = open_save_target(resolve_save_target(&explicit).unwrap(), "judgements", ts).unwrap();
        e2.append(&serde_json::json!({"run": 2})).unwrap();
        drop(e2);
        assert_eq!(std::fs::read_to_string(&explicit).unwrap().lines().count(), 2);

        // Saving both judgements and failures to directories keeps their collision suffixes matched.
        let (j_pair, f_pair) = open_save_targets(
            Some(resolve_save_target(dir.path()).unwrap()),
            Some(resolve_save_target(dir.path()).unwrap()),
            ts,
        )
        .unwrap();
        assert_eq!(j_pair.unwrap().path(), dir.path().join("judgements-1700000000-3.jsonl"));
        assert_eq!(f_pair.unwrap().path(), dir.path().join("failures-1700000000-3.jsonl"));
    }

    #[test]
    fn test_temper_verdict_identity_at_one() {
        assert_eq!(temper_verdict([0.9, 0.1], 1.0), [0.9, 0.1]);
        assert_eq!(temper_verdict([0.7, 0.2, 0.1], 1.0), [0.7, 0.2, 0.1]);
    }

    #[test]
    fn test_temper_verdict_one_hot_fixed_point() {
        // Text-mode verdicts are one-hot: 1^(1/T)=1 and 0^(1/T)=0, so
        // tempering must leave them exactly alone.
        assert_eq!(temper_verdict([1.0, 0.0], 4.0), [1.0, 0.0]);
        assert_eq!(temper_verdict([0.0, 1.0], 4.0), [0.0, 1.0]);
        assert_eq!(temper_verdict([0.0, 1.0, 0.0], 4.0), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_temper_verdict_divides_log_odds() {
        let t = temper_verdict([0.999, 0.001], 4.0);
        assert!((t[0] + t[1] - 1.0).abs() < 1e-12);
        let expected_log_odds = (0.999f64 / 0.001).ln() / 4.0;
        assert!(((t[0] / t[1]).ln() - expected_log_odds).abs() < 1e-9);
        // Overconfident 0.999 gets pulled well toward 0.5
        assert!(t[0] < 0.9 && t[0] > 0.5);
    }

    #[test]
    fn test_temper_verdict_sharpens_below_one() {
        let t = temper_verdict([0.7, 0.3], 0.5);
        let expected_log_odds = (0.7f64 / 0.3).ln() / 0.5;
        assert!(((t[0] / t[1]).ln() - expected_log_odds).abs() < 1e-9);
        assert!(t[0] > 0.7);
    }

    #[test]
    fn test_temper_verdict_extreme_temperatures_stay_finite() {
        // Very small sharpening temperatures used to underflow q^(1/T) to 0/0 = NaN.
        let tied = temper_verdict([0.5, 0.5], 0.0001);
        assert!((tied[0] - 0.5).abs() < 1e-12 && (tied[1] - 0.5).abs() < 1e-12);

        let subnormal_temp = temper_verdict([0.5, 0.5], 1e-320);
        assert!((subnormal_temp[0] - 0.5).abs() < 1e-12 && (subnormal_temp[1] - 0.5).abs() < 1e-12);

        let sharp = temper_verdict([0.6, 0.4], 0.0001);
        assert!(sharp[0].is_finite() && sharp[1].is_finite());
        assert!((sharp[0] - 1.0).abs() < 1e-12 && sharp[1] == 0.0);

        let huge = temper_verdict([0.9, 0.1], 1e300);
        assert!((huge[0] - 0.5).abs() < 1e-12 && (huge[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_temper_lineup_edges_divides_strength_log_ratios() {
        // Places 0.9 then 0.8 give Luce strengths [0.9, 0.08, 0.02]; tempering
        // each edge must divide the log-ratio of its two strengths by T.
        let verdict = nanojudge_core::LineupVerdict {
            ranking: vec![0, 1, 2],
            place_probs: vec![0.9, 0.8],
        };
        let mut edges = lineup_verdict_to_edges(&[10, 20, 30], &verdict, 0);
        temper_edges_in_place(&mut edges, 4.0);
        let s = [0.9f64, 0.08, 0.02];
        for e in &edges {
            let (i, j) = (e.slot1 as usize, e.slot2 as usize);
            let p = e.category_probs;
            assert!((p[0] + p[1] - 1.0).abs() < 1e-12);
            let expected = (s[i] / s[j]).ln() / 4.0;
            assert!(((p[0] / p[1]).ln() - expected).abs() < 1e-9, "{i} vs {j}");
        }
    }

    #[test]
    fn test_parse_criteria_single() {
        let criteria = parse_criteria("Which fruit is healthier?");
        assert_eq!(criteria, vec!["Which fruit is healthier?"]);
    }

    #[test]
    fn test_parse_criteria_multiple() {
        let input = "Which fruit is healthier?\n---CRITERION---\nWhich of these two fruits are healthiest?\n---CRITERION---\nRegarding health, which fruit should I opt for?";
        let criteria = parse_criteria(input);
        assert_eq!(criteria, vec![
            "Which fruit is healthier?",
            "Which of these two fruits are healthiest?",
            "Regarding health, which fruit should I opt for?",
        ]);
    }

    #[test]
    fn test_parse_criteria_trims_whitespace() {
        let input = "  first criterion  \n---CRITERION---\n\n  second criterion  \n";
        let criteria = parse_criteria(input);
        assert_eq!(criteria, vec!["first criterion", "second criterion"]);
    }

    #[test]
    fn test_parse_criteria_skips_empty_sections() {
        let input = "---CRITERION---\nonly this one\n---CRITERION---\n---CRITERION---";
        let criteria = parse_criteria(input);
        assert_eq!(criteria, vec!["only this one"]);
    }

    #[test]
    fn test_parse_criteria_empty_input() {
        let criteria = parse_criteria("");
        assert!(criteria.is_empty());
    }

    #[test]
    fn test_cumulative_balancing_equal_weights() {
        let weights = vec![1.0 / 3.0; 3];
        let mut cumulative = vec![0usize; 3];
        let mut rng = rand::rng();

        // Simulate 5 refit intervals of 10 pairs each.
        let mut total = 0;
        for _ in 0..5 {
            total += 10;
            assign_judgements_to_judges(10, &weights, &mut cumulative, total, &mut rng);
        }

        // After 50 total pairs with equal weights, each should have ~16-17
        assert_eq!(cumulative.iter().sum::<usize>(), 50);
        for &count in &cumulative {
            assert!((16..=17).contains(&count), "count {count} not in [16, 17]");
        }
    }

    #[test]
    fn test_cumulative_balancing_uneven_refit_intervals() {
        let weights = vec![0.5, 0.5];
        let mut cumulative = vec![0usize; 2];
        let mut rng = rand::rng();

        // Uneven refit intervals: 3, 3, 3.
        let mut total = 0;
        for _ in 0..3 {
            total += 3;
            assign_judgements_to_judges(3, &weights, &mut cumulative, total, &mut rng);
        }

        // 9 pairs split across 2 judges: should be 4 and 5
        assert_eq!(cumulative.iter().sum::<usize>(), 9);
        assert!(cumulative[0] >= 4 && cumulative[0] <= 5);
        assert!(cumulative[1] >= 4 && cumulative[1] <= 5);
    }

    #[test]
    fn test_equal_weight_judges_and_criteria_do_not_lockstep_at_refit_one() {
        // With equal weights and judgements_per_refit = 1, deterministic tie-breaking
        // would permanently pair judge 0 with criterion 0 and judge 1 with criterion 1.
        for (k, steps) in [(2usize, 100usize), (3usize, 150usize)] {
            let weights = vec![1.0 / k as f64; k];
            let mut cum_j = vec![0usize; k];
            let mut cum_c = vec![0usize; k];
            let mut rng = seed::make_rng(Some(42), seed::SUBSYSTEM_JUDGE_ASSIGN);
            let mut matrix = vec![vec![0usize; k]; k];

            for total in 1..=steps {
                let js = assign_judgements_to_judges(1, &weights, &mut cum_j, total, &mut rng);
                let cs = assign_judgements_to_judges(1, &weights, &mut cum_c, total, &mut rng);
                assert_eq!(js.len(), 1);
                assert_eq!(cs.len(), 1);
                matrix[js[0]][cs[0]] += 1;
            }

            // Cumulative quotas stay exact for both judges and criteria.
            assert_eq!(cum_j, vec![steps / k; k]);
            assert_eq!(cum_c, vec![steps / k; k]);

            // Every (judge, criterion) combination must occur, not just the diagonal.
            for (j, row) in matrix.iter().enumerate() {
                for (c, &count) in row.iter().enumerate() {
                    assert!(
                        count > 0,
                        "k={k}: judge {j} was never paired with criterion {c} (matrix={matrix:?})"
                    );
                }
            }
        }
    }

    // Hashes of the fixture items A, B, C (truncated SHA-256 of "item:A" etc.),
    // matching the identity keys the score-side tests use.
    const HASH_A: &str = "34482beefb0cc992";
    const HASH_B: &str = "b0e6004ac03e61d2";
    const HASH_C: &str = "9188835ed6d49e09";

    // Two logprobs-mode pairwise records: A>B and B>C, judged by m@http://e.
    fn seed_fixture() -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, r#"{{"refit":0,"item1":"A","item2":"B","item1_text_hash":"{HASH_A}","item2_text_hash":"{HASH_B}","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}}"#).unwrap();
        writeln!(f, r#"{{"refit":0,"item1":"B","item2":"C","item1_text_hash":"{HASH_B}","item2_text_hash":"{HASH_C}","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}}"#).unwrap();
        f
    }

    fn seed_test_engine(num_items: usize) -> RankingEngine {
        let item_ids: Vec<i64> = (0..num_items as i64).collect();
        RankingEngine::new(&item_ids, EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 1,
            regularization_strength: 0.1,
            seed: Some(0),
        })
    }

    #[test]
    fn test_seed_prior_edges_remaps_onto_run_indices() {
        let f = seed_fixture();
        let mut engine = seed_test_engine(3);
        // Deliberately order this run's items differently from the file's
        // hash-sorted order so the remap has to actually move indices:
        // B -> 0, A -> 1, C -> 2.
        let text_hashes = vec![HASH_B.to_string(), HASH_A.to_string(), HASH_C.to_string()];
        let judge_id = nanojudge_core::judge_hash("http://e", "m");
        let mut temps = HashMap::new();
        temps.insert("m@http://e".to_string(), 1.0);

        let ctx = SeedContext {
            text_hashes: &text_hashes,
            lineup_size: 2,
            run_judge_ids: &[judge_id],
            run_logprobs_mode: true,
            per_judge_verdict_temperatures: &temps,
            keep_records: false,
            verbose: false,
        };
        let (loaded, _) = seed_prior_edges(&mut engine, f.path(), &ctx, &SilentReporter).unwrap();

        // Both records load; each pairwise record is one edge.
        assert_eq!(loaded, 2);
        assert_eq!(engine.completed_edges.len(), 2);
        // A>B remaps to (1, 0); B>C remaps to (0, 2).
        let a_over_b = engine.completed_edges.iter().find(|e| e.item1 == 1 && e.item2 == 0);
        let b_over_c = engine.completed_edges.iter().find(|e| e.item1 == 0 && e.item2 == 2);
        assert!(a_over_b.is_some(), "A>B edge should remap to (1,0)");
        assert!(b_over_c.is_some(), "B>C edge should remap to (0,2)");
        // Every seeded edge carries the file judge's id.
        assert!(engine.completed_edges.iter().all(|e| e.judge_id == judge_id));
    }

    #[test]
    fn test_seed_prior_edges_skips_unknown_items() {
        let f = seed_fixture();
        let mut engine = seed_test_engine(2);
        // This run has only A and B; C is absent, so the B>C edge must be
        // dropped while A>B still seeds.
        let text_hashes = vec![HASH_A.to_string(), HASH_B.to_string()];
        let judge_id = nanojudge_core::judge_hash("http://e", "m");
        let mut temps = HashMap::new();
        temps.insert("m@http://e".to_string(), 1.0);

        let ctx = SeedContext {
            text_hashes: &text_hashes,
            lineup_size: 2,
            run_judge_ids: &[judge_id],
            run_logprobs_mode: true,
            per_judge_verdict_temperatures: &temps,
            keep_records: false,
            verbose: false,
        };
        let (loaded, _) = seed_prior_edges(&mut engine, f.path(), &ctx, &SilentReporter).unwrap();

        // Only A>B survives; it remaps to (0, 1).
        assert_eq!(loaded, 1);
        assert_eq!(engine.completed_edges.len(), 1);
        assert_eq!(engine.completed_edges[0].item1, 0);
        assert_eq!(engine.completed_edges[0].item2, 1);
    }

    #[test]
    fn test_seed_prior_edges_counts_contributing_lineup_judgements() {
        // Three 3-item lineups; this run has only A, B, C. Lineup 1 seeds all 3
        // of its edges, lineup 2 (A, B, D) seeds only A-B, and lineup 3
        // (A, D, E) seeds nothing. Two judgements contributed, from 4 edges.
        const HASH_D: &str = "dddddddddddddddd";
        const HASH_E: &str = "eeeeeeeeeeeeeeee";
        let mut f = tempfile::NamedTempFile::new().unwrap();
        for (names, hashes) in [
            (r#""A","B","C""#, [HASH_A, HASH_B, HASH_C]),
            (r#""A","B","D""#, [HASH_A, HASH_B, HASH_D]),
            (r#""A","D","E""#, [HASH_A, HASH_D, HASH_E]),
        ] {
            writeln!(f, r#"{{"refit":0,"items":[{names}],"item_text_hashes":["{}","{}","{}"],"ranking":[0,1,2],"place_probs":[0.9,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}}"#, hashes[0], hashes[1], hashes[2]).unwrap();
        }
        let mut engine = seed_test_engine(3);
        let text_hashes = vec![HASH_A.to_string(), HASH_B.to_string(), HASH_C.to_string()];
        let judge_id = nanojudge_core::judge_hash("http://e", "m");
        let mut temps = HashMap::new();
        temps.insert("m@http://e".to_string(), 1.0);

        let ctx = SeedContext {
            text_hashes: &text_hashes,
            lineup_size: 3,
            run_judge_ids: &[judge_id],
            run_logprobs_mode: true,
            per_judge_verdict_temperatures: &temps,
            keep_records: false,
            verbose: false,
        };
        let (loaded, _) = seed_prior_edges(&mut engine, f.path(), &ctx, &SilentReporter).unwrap();

        assert_eq!(loaded, 2);
        assert_eq!(engine.completed_edges.len(), 4);
        assert_eq!(
            engine.completed_lineups(),
            vec![(vec![0, 1, 2], JudgementSlot { judge_id, criterion_id: 0 })]
        );
    }

    use std::sync::atomic::AtomicUsize;

    /// A stand-in judgement: `Some` is a verdict, `None` an unparseable reply.
    fn reply(verdict: Option<u8>) -> Result<Judged<Option<u8>>, JudgementError> {
        Ok(Judged { result: verdict, temperature: 0.5 })
    }

    async fn judge_counted(
        cell: Option<ReuseCell<Option<u8>>>,
        sends: &AtomicUsize,
        outcome: Result<Judged<Option<u8>>, JudgementError>,
    ) -> Result<(Option<u8>, bool), JudgementError> {
        judge_or_reuse(cell, Option::is_some, || async {
            sends.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            outcome
        })
        .await
        .map(|(judged, reused)| (judged.result, reused))
    }

    #[tokio::test]
    async fn test_judge_or_reuse_sends_once_per_prompt() {
        let sends = AtomicUsize::new(0);
        let cell = Arc::new(OnceCell::new());
        assert_eq!(judge_counted(Some(cell.clone()), &sends, reply(Some(1))).await, Ok((Some(1), false)));
        // The stored verdict comes back, not this attempt's.
        assert_eq!(judge_counted(Some(cell.clone()), &sends, reply(Some(2))).await, Ok((Some(1), true)));
        assert_eq!(sends.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_judge_or_reuse_without_cell_always_sends() {
        let sends = AtomicUsize::new(0);
        assert_eq!(judge_counted(None, &sends, reply(Some(1))).await, Ok((Some(1), false)));
        assert_eq!(judge_counted(None, &sends, reply(Some(2))).await, Ok((Some(2), false)));
        assert_eq!(sends.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn test_judge_or_reuse_resends_after_failure_or_no_verdict() {
        let sends = AtomicUsize::new(0);
        let cell = Arc::new(OnceCell::new());
        assert_eq!(
            judge_counted(
                Some(cell.clone()),
                &sends,
                Err(JudgementError::Failed { message: "down".into(), retries_used: 0 }),
            )
            .await,
            Err(JudgementError::Failed { message: "down".into(), retries_used: 0 })
        );
        assert_eq!(judge_counted(Some(cell.clone()), &sends, reply(None)).await, Ok((None, false)));
        assert_eq!(judge_counted(Some(cell.clone()), &sends, reply(Some(3))).await, Ok((Some(3), false)));
        assert_eq!(judge_counted(Some(cell.clone()), &sends, reply(Some(4))).await, Ok((Some(3), true)));
        assert_eq!(sends.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn test_judge_or_reuse_concurrent_copies_wait_for_the_first() {
        let sends = AtomicUsize::new(0);
        let cell = Arc::new(OnceCell::new());
        let (first, second) = tokio::join!(
            judge_counted(Some(cell.clone()), &sends, reply(Some(1))),
            judge_counted(Some(cell.clone()), &sends, reply(Some(2))),
        );
        assert_eq!(first, Ok((Some(1), false)));
        assert_eq!(second, Ok((Some(1), true)));
        assert_eq!(sends.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_judge_or_reuse_concurrent_copy_sends_after_first_fails() {
        let sends = AtomicUsize::new(0);
        let cell = Arc::new(OnceCell::new());
        let (first, second) = tokio::join!(
            judge_counted(
                Some(cell.clone()),
                &sends,
                Err(JudgementError::Failed { message: "down".into(), retries_used: 0 }),
            ),
            judge_counted(Some(cell.clone()), &sends, reply(Some(2))),
        );
        assert_eq!(
            first,
            Err(JudgementError::Failed { message: "down".into(), retries_used: 0 })
        );
        assert_eq!(second, Ok((Some(2), false)));
        assert_eq!(sends.load(Ordering::SeqCst), 2);
    }

    /// A judge that reuses results with deliberation off, unless `temperature`
    /// is above 0 in text mode.
    fn reuse_judge(temperature: f64, logprobs: bool) -> ResolvedJudge {
        ResolvedJudge {
            endpoint: "http://e".into(),
            model: "m".into(),
            api_key: None,
            temperature,
            temperature_jitter: 0.0,
            presence_penalty: None,
            top_p: None,
            logprobs,
            concurrency: 1,
            weight: 1.0,
            min_logprob_coverage: 0.0,
            verdict_temperature: 1.0,
            max_tokens: 16,
            reasoning_effort: Some("none".into()),
            chat_template_kwargs: None,
            provider: None,
            request_timeout: None,
            judge_id: judge_hash("http://e", "m"),
            display_name: "m".into(),
        }
    }

    /// A saved pair record from `reuse_judge`'s judge with matching settings.
    fn reuse_record(temperature: f64, logprobs: bool) -> serde_json::Value {
        let mut record = serde_json::json!({
            "judge_model": "m", "judge_endpoint": "http://e",
            "logprobs": logprobs,
            "deliberation": false, "reasoning_effort": "none",
            "provider": null, "chat_template_kwargs": null,
            "prompt_hash": "00000000000000ff", "temperature": temperature,
            "hit_max_tokens": false, "category_probs": [1.0, 0.0],
            "response": "Verdict: Option 1",
        });
        if logprobs {
            record["logprob_coverage"] = serde_json::json!(1.0);
        }
        record
    }

    fn reused_keys(records: Vec<serde_json::Value>, judge: ResolvedJudge, lineup_size: usize) -> Vec<(usize, u64)> {
        loaded_reuse_entries(records, &[judge], false, lineup_size, Path::new("f.jsonl"))
            .unwrap()
            .iter()
            .map(|l| l.key)
            .collect()
    }

    #[test]
    fn test_reuses_results_only_for_unsampled_verdicts() {
        assert!(reuses_results(&reuse_judge(0.0, false), false, 2));
        assert!(reuses_results(&reuse_judge(0.7, true), false, 2));
        assert!(!reuses_results(&reuse_judge(0.7, false), false, 2));
        assert!(!reuses_results(&reuse_judge(0.0, false), true, 2));
        let mut reasoning = reuse_judge(0.0, false);
        reasoning.reasoning_effort = None;
        assert!(!reuses_results(&reasoning, false, 2));

        // Lineups (size >= 3) sample earlier ranks before conditioning later
        // ones, so logprobs mode is only deterministic at temperature 0.
        assert!(!reuses_results(&reuse_judge(0.7, true), false, 3));
        assert!(reuses_results(&reuse_judge(0.0, true), false, 3));
    }

    #[test]
    fn test_loaded_reuse_keeps_matching_judgement() {
        let entries = loaded_reuse_entries(vec![reuse_record(0.0, false)], &[reuse_judge(0.0, false)], false, 2, Path::new("f.jsonl")).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].key, (0, 0xff));
        assert_eq!(entries[0].temperature, 0.0);
        assert_eq!(entries[0].response_text.as_deref(), Some("Verdict: Option 1"));
        assert_eq!(entries[0].reasoning_text, None);
    }

    #[test]
    fn test_loaded_reuse_skips_changed_settings() {
        for (field, value) in [
            ("logprobs", serde_json::json!(true)),
            ("deliberation", serde_json::json!(true)),
            ("reasoning_effort", serde_json::json!("low")),
            ("provider", serde_json::json!({"order": ["x"]})),
            ("chat_template_kwargs", serde_json::json!({"enable_thinking": false})),
        ] {
            let mut record = reuse_record(0.0, false);
            record[field] = value;
            assert!(reused_keys(vec![record], reuse_judge(0.0, false), 2).is_empty(), "{field}");
        }
    }

    #[test]
    fn test_loaded_reuse_text_and_lineup_modes_need_temperature_zero() {
        assert!(reused_keys(vec![reuse_record(0.7, false)], reuse_judge(0.0, false), 2).is_empty());
        assert_eq!(reused_keys(vec![reuse_record(0.7, true)], reuse_judge(0.7, true), 2), vec![(0, 0xff)]);
        // Lineups (size >= 3) also require temperature 0 even with logprobs.
        assert!(reused_keys(vec![reuse_record(0.7, true)], reuse_judge(0.0, true), 3).is_empty());
        assert_eq!(reused_keys(vec![reuse_record(0.0, true)], reuse_judge(0.0, true), 3), vec![(0, 0xff)]);
    }

    #[test]
    fn test_loaded_reuse_checks_logprob_coverage() {
        let make_judge = || {
            let mut judge = reuse_judge(0.0, true);
            judge.min_logprob_coverage = 0.95;
            judge
        };

        // Above or equal to threshold: eligible, preserving measured coverage.
        let mut exact = reuse_record(0.0, true);
        exact["logprob_coverage"] = serde_json::json!(0.95);
        let entries = loaded_reuse_entries(vec![exact], &[make_judge()], false, 2, Path::new("f.jsonl")).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].logprob_coverage, Some(0.95));

        // JSON save/load must round-trip coverage bit-identically (serde_json float_roundtrip)
        // so a value on or just above a threshold never drifts below it on reload.
        for ulp in 0..64u64 {
            let cov = f64::from_bits(0.95_f64.to_bits() + ulp);
            let mut rec = reuse_record(0.0, true);
            rec["logprob_coverage"] = serde_json::json!(cov);
            let reloaded: serde_json::Value =
                serde_json::from_str(&serde_json::to_string(&rec).unwrap()).unwrap();
            let mut tight_judge = make_judge();
            tight_judge.min_logprob_coverage = cov;
            let entries = loaded_reuse_entries(
                vec![reloaded],
                &[tight_judge],
                false,
                2,
                Path::new("f.jsonl"),
            )
            .unwrap();
            assert_eq!(entries.len(), 1, "ulp +{ulp}: {cov:?} drifted on JSON round-trip");
            assert_eq!(entries[0].logprob_coverage.unwrap().to_bits(), cov.to_bits());
        }

        let mut above = reuse_record(0.0, true);
        above["logprob_coverage"] = serde_json::json!(0.99);
        assert_eq!(reused_keys(vec![above.clone()], make_judge(), 2), vec![(0, 0xff)]);
        assert_eq!(reused_keys(vec![above], make_judge(), 3), vec![(0, 0xff)]);

        // Below threshold (stricter run): skipped without failing the load.
        let mut loose = reuse_record(0.0, true);
        loose["logprob_coverage"] = serde_json::json!(0.80);
        assert!(reused_keys(vec![loose.clone()], make_judge(), 2).is_empty());
        assert!(reused_keys(vec![loose.clone()], make_judge(), 3).is_empty());

        // Missing logprob_coverage fails the load loudly, like other reuse fields.
        let mut missing = reuse_record(0.0, true);
        missing.as_object_mut().unwrap().remove("logprob_coverage");
        let err = loaded_reuse_entries(vec![missing], &[make_judge()], false, 2, Path::new("f.jsonl"))
            .err()
            .expect("missing logprob_coverage must fail");
        assert!(err.to_string().contains("has no logprob_coverage field"), "{err}");

        // If an earlier record for the same prompt falls below the threshold and
        // a later one clears it, the eligible record still seeds the cache.
        let mut good = reuse_record(0.0, true);
        good["logprob_coverage"] = serde_json::json!(0.97);
        let entries = loaded_reuse_entries(
            vec![loose, good],
            &[make_judge()],
            false,
            2,
            Path::new("f.jsonl"),
        )
        .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].logprob_coverage, Some(0.97));

        // Malformed null, non-numeric, or non-positive logprob_coverage fails loudly.
        for bad in [
            serde_json::Value::Null,
            serde_json::json!("0.95"),
            serde_json::json!(0.0),
            serde_json::json!(-0.1),
        ] {
            let mut rec = reuse_record(0.0, true);
            rec["logprob_coverage"] = bad;
            let err = loaded_reuse_entries(vec![rec], &[make_judge()], false, 2, Path::new("f.jsonl"))
                .err()
                .expect("malformed logprob_coverage must fail");
            assert!(err.to_string().contains("malformed logprob_coverage"), "{err}");
        }

        // Text mode ignores logprob_coverage and still reuses normally.
        let mut text_judge = reuse_judge(0.0, false);
        text_judge.min_logprob_coverage = 0.95;
        let entries = loaded_reuse_entries(
            vec![reuse_record(0.0, false)],
            &[text_judge],
            false,
            2,
            Path::new("f.jsonl"),
        )
        .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].logprob_coverage, None);
    }

    #[test]
    fn test_error_categories_for_rank_helpers() {
        let err = resolve_save_target(Path::new("/nonexistent-nanojudge-dir/out.jsonl")).unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err:?}");

        let err = sort_and_dedup_items(
            vec!["A".into(), "A2".into()],
            vec!["same".into(), "same".into()],
        ).unwrap_err();
        assert!(matches!(err, Error::Input(_)), "{err:?}");

        // seed_prior_edges rejects mismatched logprobs mode as Error::Input.
        let f = seed_fixture();
        let mut engine = seed_test_engine(3);
        let text_hashes = vec![HASH_A.to_string(), HASH_B.to_string(), HASH_C.to_string()];
        let judge_id = nanojudge_core::judge_hash("http://e", "m");
        let mut temps = HashMap::new();
        temps.insert("m@http://e".to_string(), 1.0);
        let ctx = SeedContext {
            text_hashes: &text_hashes,
            lineup_size: 2,
            run_judge_ids: &[judge_id],
            run_logprobs_mode: false,
            per_judge_verdict_temperatures: &temps,
            keep_records: false,
            verbose: false,
        };
        let err = seed_prior_edges(&mut engine, f.path(), &ctx, &SilentReporter).unwrap_err();
        assert!(matches!(err, Error::Input(_)), "{err:?}");
        assert!(err.to_string().contains("logprobs mode"), "{err}");
    }

    #[tokio::test]
    async fn test_fatal_endpoint_error_aborts_run_and_sibling_requests() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Fake endpoint: first connection stalls for 10s; second immediately
        // replies 200 OK without `logprobs` while logprobs mode is on.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let mut req_num = 0usize;
            while let Ok((mut stream, _)) = listener.accept().await {
                req_num += 1;
                let n = req_num;
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    if n == 1 {
                        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                    }
                    let body = r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let mut cfg_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            cfg_file,
            "logprobs = true\n\
             deliberation_enabled = false\n\
             judgements_per_item = 2\n\
             judgements_per_refit = 2\n\
             \n\
             [[judge]]\n\
             endpoint = \"http://127.0.0.1:{port}\"\n\
             model = \"broken-judge\"\n\
             temperature = 0.0\n\
             reasoning_effort = \"none\"\n\
             concurrency = 2\n"
        ).unwrap();

        let args = <crate::args::Cli as clap::Parser>::parse_from([
            "nanojudge",
            "rank",
            "--config", cfg_file.path().to_str().unwrap(),
            "--criterion", "Which is better?",
            "--item", "alpha",
            "--item", "beta",
            "--item", "gamma",
            "--skip-probe",
        ]);
        let crate::args::Commands::Rank(rank_args) = args.command else {
            unreachable!();
        };

        let start = std::time::Instant::now();
        let err = run(rank_args, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
            .await
            .unwrap_err();
        let elapsed = start.elapsed();
        server.abort();

        assert!(matches!(err, Error::Endpoint(_)), "expected Error::Endpoint, got {err:?}");
        assert!(err.to_string().contains("returned no logprobs"), "{err}");
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "expected immediate abort of sibling 10s request, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn test_cancelled_before_any_judgement_returns_no_results() {
        let mut cfg_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            cfg_file,
            "logprobs = false\n\
             deliberation_enabled = false\n\
             judgements_per_item = 2\n\
             \n\
             [[judge]]\n\
             endpoint = \"http://127.0.0.1:9\"\n\
             model = \"unused-judge\"\n\
             temperature = 0.0\n\
             reasoning_effort = \"none\"\n"
        ).unwrap();

        let args = <crate::args::Cli as clap::Parser>::parse_from([
            "nanojudge",
            "rank",
            "--config", cfg_file.path().to_str().unwrap(),
            "--criterion", "Which is better?",
            "--item", "alpha",
            "--item", "beta",
            "--skip-probe",
        ]);
        let crate::args::Commands::Rank(rank_args) = args.command else {
            unreachable!();
        };

        let cancelled = Arc::new(AtomicBool::new(true));
        let err = run(rank_args, cancelled, Arc::new(SilentReporter)).await.unwrap_err();
        assert!(matches!(err, Error::NoResults(_)), "expected Error::NoResults, got {err:?}");
        assert!(err.to_string().contains("No results to score"), "{err}");
    }

    #[tokio::test]
    async fn test_rank_run_returns_structured_ranking_output() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    // Always pick whichever option contains "winner".
                    let opt1_wins = req
                        .find("Option 1:")
                        .and_then(|o1| req.find("Option 2:").map(|o2| req[o1..o2].contains("winner")))
                        .unwrap_or(true);
                    let verdict = if opt1_wins { "Verdict: Option 1" } else { "Verdict: Option 2" };
                    let body = serde_json::json!({
                        "choices": [{"message": {"content": verdict}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let mut cfg_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            cfg_file,
            "logprobs = false\n\
             deliberation_enabled = false\n\
             judgements_per_item = 2\n\
             \n\
             [[judge]]\n\
             endpoint = \"http://127.0.0.1:{port}\"\n\
             model = \"mock-judge\"\n\
             temperature = 0.0\n\
             reasoning_effort = \"none\"\n\
             concurrency = 2\n"
        ).unwrap();

        let args = <crate::args::Cli as clap::Parser>::parse_from([
            "nanojudge",
            "rank",
            "--config", cfg_file.path().to_str().unwrap(),
            "--criterion", "Which is better?",
            "--item", "winner",
            "--item", "loser",
            "--skip-probe",
        ]);
        let crate::args::Commands::Rank(rank_args) = args.command else {
            unreachable!();
        };

        let out = run(rank_args, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
            .await
            .unwrap();
        server.abort();

        assert_eq!(out.total_judgements, 2);
        assert_eq!(out.scoring.rankings.len(), 2);
        let top_name = &out.item_names[out.scoring.rankings[0].item as usize];
        assert_eq!(top_name, "winner");
        // Verify JSON rendering works directly on the returned struct.
        let parsed: serde_json::Value = serde_json::from_str(&output::to_json(&out)).unwrap();
        assert_eq!(parsed["items"][0]["name"], "winner");
    }

    #[tokio::test]
    async fn test_custom_reporter_captures_rank_diagnostics() {
        struct CaptureReporter(std::sync::Mutex<Vec<String>>);
        impl Reporter for CaptureReporter {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_string());
            }
        }

        let mut cfg_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            cfg_file,
            "logprobs = false\n\
             deliberation_enabled = false\n\
             judgements_per_item = 2\n\
             \n\
             [[judge]]\n\
             endpoint = \"http://127.0.0.1:9\"\n\
             model = \"unused-judge\"\n\
             temperature = 0.0\n\
             reasoning_effort = \"none\"\n"
        ).unwrap();

        let args = <crate::args::Cli as clap::Parser>::parse_from([
            "nanojudge",
            "rank",
            "--config", cfg_file.path().to_str().unwrap(),
            "--criterion", "Which is better?",
            "--item", "alpha",
            "--item", "beta",
            "--skip-probe",
        ]);
        let crate::args::Commands::Rank(rank_args) = args.command else {
            unreachable!();
        };

        let reporter = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let cancelled = Arc::new(AtomicBool::new(true));
        let err = run(rank_args, cancelled, reporter.clone()).await.unwrap_err();
        assert!(matches!(err, Error::NoResults(_)));

        let lines = reporter.0.lock().unwrap();
        assert!(lines.iter().any(|l| l.contains("Running without logprobs")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Cancelled. 0 judgements completed before interrupt.")), "{lines:?}");
    }

    #[tokio::test]
    async fn test_rank_run_request_in_memory_without_config_file() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let seen_auth = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_auth_server = seen_auth.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let seen_auth = seen_auth_server.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if let Some(auth_line) = req.lines().find(|l| l.to_ascii_lowercase().starts_with("authorization:")) {
                        seen_auth.lock().unwrap().push(auth_line.trim().to_string());
                    }
                    let opt1_wins = req
                        .find("[Option 1:")
                        .and_then(|o1| req.find("[Option 2:").map(|o2| req[o1..o2].contains("golden body")))
                        .unwrap_or(true);
                    let verdict = if opt1_wins { "Verdict: Option 1" } else { "Verdict: Option 2" };
                    let body = serde_json::json!({
                        "choices": [{"message": {"content": verdict}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let req = RankRequest {
            items: vec![
                Item::new("Best Doc", "the golden body text"),
                Item::new("Other Doc", "the plain body text"),
            ],
            criteria: vec!["Criterion A".into(), "Criterion B".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(2),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "mock-judge".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(2),
                    api_key: Some("in-memory-secret".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            prompt_template: Some(
                "$criterion\n[Option 1: $name1] $option1\n[Option 2: $name2] $option2\nVerdict: Option 1\nVerdict: Option 2".into()
            ),
            skip_probe: true,
            emit_interim_rankings: true,
            ..Default::default()
        };

        let out = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
            .await
            .unwrap();
        server.abort();

        assert_eq!(out.total_judgements, 2);
        let top_name = &out.item_names[out.scoring.rankings[0].item as usize];
        assert_eq!(top_name, "Best Doc");
        let interim = out.interim_rankings.as_ref().expect("emit_interim_rankings was true");
        assert!(!interim.is_empty());
        assert_eq!(interim.last().unwrap().1[0], "Best Doc");
        let auths = seen_auth.lock().unwrap();
        assert!(!auths.is_empty());
        assert!(auths.iter().all(|h| h.contains("Bearer in-memory-secret")), "{auths:?}");
    }

    #[tokio::test]
    async fn test_cli_blank_criterion_rejected() {
        let mut cfg_file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            cfg_file,
            "logprobs = false\n\
             deliberation_enabled = false\n\
             judgements_per_item = 2\n\
             \n\
             [[judge]]\n\
             endpoint = \"http://127.0.0.1:9\"\n\
             model = \"unused-judge\"\n\
             temperature = 0.0\n\
             reasoning_effort = \"none\"\n"
        )
        .unwrap();

        let args = <crate::args::Cli as clap::Parser>::parse_from([
            "nanojudge",
            "rank",
            "--config", cfg_file.path().to_str().unwrap(),
            "--criterion", "   ",
            "--item", "alpha",
            "--item", "beta",
            "--skip-probe",
        ]);
        let crate::args::Commands::Rank(rank_args) = args.command else {
            unreachable!();
        };

        let err = prepare(rank_args, Arc::new(SilentReporter)).await.err().unwrap();
        assert!(matches!(err, Error::Input(_)), "{err:?}");
        assert!(err.to_string().contains("Criterion cannot be empty"), "{err}");
    }

    #[tokio::test]
    async fn test_save_files_not_created_when_startup_validation_fails() {
        let dir = tempfile::tempdir().unwrap();
        let judgements_path = dir.path().join("judgements.jsonl");
        let failures_path = dir.path().join("failures.jsonl");

        let make_req = |load_judgements: Option<PathBuf>,
                        save_successful: Option<PathBuf>,
                        save_failed: Option<PathBuf>| RankRequest {
            items: vec![Item::from("alpha"), Item::from("beta")],
            criteria: vec!["Which is better?".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(2),
                save_successful_judgements: save_successful,
                save_failed_judgements: save_failed,
                judge: Some(vec![config::JudgeConfig {
                    endpoint: "http://127.0.0.1:9".into(),
                    model: "unused-judge".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            load_judgements,
            skip_probe: true,
            ..Default::default()
        };

        // 1. Invalid --load-judgements (missing file) must not create save or failure files.
        let err = run_request(
            make_req(
                Some(dir.path().join("missing.jsonl")),
                Some(judgements_path.clone()),
                Some(failures_path.clone()),
            ),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err:?}");
        assert!(!judgements_path.exists());
        assert!(!failures_path.exists());

        // 2. Passing the same nonexistent path to load and save must fail instead of creating it first.
        let err = run_request(
            make_req(
                Some(judgements_path.clone()),
                Some(judgements_path.clone()),
                None,
            ),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err:?}");
        assert!(!judgements_path.exists());

        // 3. Bad failures path (nonexistent parent dir) must not leave an empty judgements file behind.
        let err = run_request(
            make_req(
                None,
                Some(judgements_path.clone()),
                Some(dir.path().join("no-such-dir/failures.jsonl")),
            ),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err:?}");
        assert!(!judgements_path.exists());

        // 4. If opening failures_file fails after an auto-generated judgements file
        //    is reserved in a directory, the empty generated file is cleaned up.
        let auto_dir = dir.path().join("auto-logs");
        std::fs::create_dir(&auto_dir).unwrap();
        let file_as_parent = dir.path().join("not-a-dir");
        std::fs::write(&file_as_parent, b"").unwrap();
        let err = run_request(
            make_req(
                None,
                Some(auto_dir.clone()),
                Some(file_as_parent.join("failures.jsonl")),
            ),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, Error::Io(_)), "{err:?}");
        assert!(std::fs::read_dir(&auto_dir).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn test_pairwise_retry_log_uses_item_titles_not_body_text() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct CaptureReporter(std::sync::Mutex<Vec<String>>);
        impl Reporter for CaptureReporter {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_string());
            }
        }

        let requests = Arc::new(AtomicUsize::new(0));
        let requests_server = requests.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let req_num = requests_server.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let resp = if req_num == 0 {
                        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom"
                            .to_string()
                    } else {
                        let body = serde_json::json!({
                            "choices": [{"message": {"content": "Verdict: Option 1"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                        })
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    };
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let req = RankRequest {
            items: vec![
                Item::new("Alpha Title", "SECRET_ALPHA_BODY"),
                Item::new("Beta Title", "SECRET_BETA_BODY"),
            ],
            criteria: vec!["Which is better?".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(1),
                retries: Some(1),
                verbose: Some(true),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "mock-judge".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(1),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };

        let reporter = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let _out = run_request(req, Arc::new(AtomicBool::new(false)), reporter.clone())
            .await
            .unwrap();
        server.abort();

        let lines = reporter.0.lock().unwrap();
        let retry_line = lines
            .iter()
            .find(|l| l.contains("Retry 1/1"))
            .unwrap_or_else(|| panic!("expected a retry log line, got: {lines:?}"));
        assert!(retry_line.contains("Alpha Title") && retry_line.contains("Beta Title"), "{retry_line}");
        assert!(!retry_line.contains("SECRET_ALPHA_BODY"), "{retry_line}");
        assert!(!retry_line.contains("SECRET_BETA_BODY"), "{retry_line}");
    }

    #[tokio::test]
    async fn test_worker_task_panic_propagates_in_pairwise_and_lineup() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct PanicOnRetryReporter;
        impl Reporter for PanicOnRetryReporter {
            fn line(&self, msg: &str) {
                if msg.contains("Retry 1/") {
                    panic!("worker panic sentinel");
                }
            }
            fn raw(&self, _text: &str) {}
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom";
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        for lineup_size in [2usize, 3usize] {
            let req = RankRequest {
                items: vec![Item::from("alpha"), Item::from("beta"), Item::from("gamma")],
                criteria: vec!["Which is better?".into()],
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(false),
                    lineup_size: Some(lineup_size),
                    judgements_per_item: Some(1),
                    retries: Some(1),
                    verbose: Some(true),
                    judge: Some(vec![config::JudgeConfig {
                        endpoint: format!("http://127.0.0.1:{port}"),
                        model: "mock-judge".into(),
                        temperature: Some(0.0),
                        reasoning_effort: Some("none".into()),
                        concurrency: Some(2),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                skip_probe: true,
                ..Default::default()
            };

            let join_err = tokio::spawn(run_request(
                req,
                Arc::new(AtomicBool::new(false)),
                Arc::new(PanicOnRetryReporter),
            ))
            .await
            .expect_err(&format!("lineup_size={lineup_size}: expected worker panic to propagate"));
            assert!(join_err.is_panic(), "lineup_size={lineup_size}: {join_err}");
            let payload = join_err.into_panic();
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(msg.contains("worker panic sentinel"), "lineup_size={lineup_size}: {msg:?}");
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_rank_aborts_tasks_when_future_dropped() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::Notify;

        for lineup_size in [2usize, 3usize] {
            let requests = Arc::new(AtomicUsize::new(0));
            let first_started = Arc::new(Notify::new());
            let release = Arc::new(Notify::new());
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();

            let (req_srv, start_srv, rel_srv) = (requests.clone(), first_started.clone(), release.clone());
            let server = tokio::spawn(async move {
                let verdict = if lineup_size == 2 {
                    "Verdict: Option 1"
                } else {
                    "First place is Option A\nSecond place is Option B\nThird place is Option C"
                };
                let body = serde_json::json!({
                    "choices": [{"message": {"content": verdict}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                while let Ok((mut stream, _)) = listener.accept().await {
                    let (req_c, start_c, rel_c, resp) =
                        (req_srv.clone(), start_srv.clone(), rel_srv.clone(), resp.clone());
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

            let req = RankRequest {
                items: vec![Item::from("alpha"), Item::from("beta"), Item::from("gamma")],
                criteria: vec!["Which is better?".into()],
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(false),
                    lineup_size: Some(lineup_size),
                    judgements_per_item: Some(4),
                    judge: Some(vec![config::JudgeConfig {
                        endpoint: format!("http://127.0.0.1:{port}"),
                        model: "mock-judge".into(),
                        temperature: Some(0.0),
                        reasoning_effort: Some("none".into()),
                        concurrency: Some(1),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                skip_probe: true,
                ..Default::default()
            };

            tokio::select! {
                res = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter)) => {
                    panic!("lineup_size={lineup_size}: rank should have been cancelled before completing: {res:?}");
                }
                _ = first_started.notified() => {}
            }

            release.notify_waiters();
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            assert_eq!(
                requests.load(Ordering::SeqCst),
                1,
                "lineup_size={lineup_size}: dropped rank future leaked background requests"
            );

            server.abort();
        }
    }

    #[tokio::test]
    async fn test_loaded_reuse_respects_stricter_logprob_coverage_end_to_end() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn spawn_mock(body: String) -> (u16, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
            let requests = Arc::new(AtomicUsize::new(0));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let req_srv = requests.clone();
            let handle = tokio::spawn(async move {
                while let Ok((mut stream, _)) = listener.accept().await {
                    let (req_c, resp) = (req_srv.clone(), resp.clone());
                    tokio::spawn(async move {
                        let mut buf = [0u8; 8192];
                        let _ = stream.read(&mut buf).await;
                        req_c.fetch_add(1, Ordering::SeqCst);
                        let _ = stream.write_all(resp.as_bytes()).await;
                    });
                }
            });
            (port, requests, handle)
        }

        // --- Pairwise (0.80 coverage: 0.60 on Option 1, 0.20 on Option 2) ---
        let pair_body = serde_json::json!({
            "choices": [{
                "message": {"content": "Verdict: Option 1"},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {"token": "Verdict: Option "},
                        {
                            "token": "1",
                            "top_logprobs": [
                                {"token": "1", "logprob": (0.60_f64).ln()},
                                {"token": "2", "logprob": (0.20_f64).ln()}
                            ]
                        }
                    ]
                }
            }]
        })
        .to_string();
        let (port, requests, server) = spawn_mock(pair_body).await;
        let dir = tempfile::tempdir().unwrap();
        let loose_path = dir.path().join("loose.jsonl");
        let same_path = dir.path().join("same.jsonl");
        let strict_path = dir.path().join("strict.jsonl");
        let missing_cov_path = dir.path().join("missing_cov.jsonl");

        let make_pair_req = |min_cov: f64,
                             jpi: usize,
                             load: Option<PathBuf>,
                             save: Option<PathBuf>| RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(true),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(jpi),
                min_logprob_coverage: Some(min_cov),
                seed: Some(4),
                retries: Some(0),
                save_successful_judgements: save,
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(1),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            load_judgements: load,
            skip_probe: true,
            ..Default::default()
        };

        // 1. Loose run (0.75): populates both ordered prompts and saves logprob_coverage ≈ 0.80.
        let out1 = run_request(
            make_pair_req(0.75, 12, None, Some(loose_path.clone())),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap();
        assert_eq!(out1.total_judgements, 12);
        let loose_lines: Vec<serde_json::Value> = std::fs::read_to_string(&loose_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(loose_lines.len(), 12);
        for rec in &loose_lines {
            let cov = rec["logprob_coverage"].as_f64().expect("saved record must carry logprob_coverage");
            assert!((cov - 0.80).abs() < 1e-9, "coverage={cov}");
        }

        // 2. Unchanged threshold (0.75): reuses with 0 HTTP requests and preserves coverage.
        requests.store(0, Ordering::SeqCst);
        let out2 = run_request(
            make_pair_req(0.75, 2, Some(loose_path.clone()), Some(same_path.clone())),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap();
        assert_eq!(requests.load(Ordering::SeqCst), 0, "unchanged threshold should reuse");
        assert_eq!(out2.total_judgements, 14);
        assert_eq!(out2.loaded_judgements, Some(12));
        let same_lines: Vec<serde_json::Value> = std::fs::read_to_string(&same_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(same_lines.len(), 2);
        for rec in &same_lines {
            assert_eq!(rec["reused"], true);
            let cov = rec["logprob_coverage"].as_f64().expect("reused record must preserve logprob_coverage");
            assert!((cov - 0.80).abs() < 1e-9, "coverage={cov}");
        }

        // 3. Stricter threshold (0.95) against the same 0.80 mock: does NOT reuse,
        //    sends fresh requests which fail the 0.95 parser check (0 new successes).
        requests.store(0, Ordering::SeqCst);
        let err3 = run_request(
            make_pair_req(0.95, 2, Some(loose_path.clone()), Some(strict_path.clone())),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err3, Error::NoResults(_)), "{err3:?}");
        assert_eq!(requests.load(Ordering::SeqCst), 2, "stricter threshold must request fresh judgements");
        assert!(std::fs::read_to_string(&strict_path).unwrap().is_empty());

        // 4. Chained reuse from same.jsonl under stricter threshold (0.95) is also blocked.
        requests.store(0, Ordering::SeqCst);
        let err4 = run_request(
            make_pair_req(0.95, 2, Some(same_path.clone()), None),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err4, Error::NoResults(_)), "{err4:?}");
        assert_eq!(requests.load(Ordering::SeqCst), 2, "chained stricter run must not reuse");

        // 5. Stricter threshold (0.95) when the endpoint now clears 0.95 (0.98 coverage):
        //    keeps all 12 historical edges AND requests fresh judgements instead of reusing.
        let strict_body = serde_json::json!({
            "choices": [{
                "message": {"content": "Verdict: Option 1"},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {"token": "Verdict: Option "},
                        {
                            "token": "1",
                            "top_logprobs": [
                                {"token": "1", "logprob": (0.88_f64).ln()},
                                {"token": "2", "logprob": (0.10_f64).ln()}
                            ]
                        }
                    ]
                }
            }]
        })
        .to_string();
        let (sport, srequests, sserver) = spawn_mock(strict_body).await;
        // Rewrite endpoint in loose.jsonl to match the new mock port so judge_id matches.
        let strict_seed_path = dir.path().join("loose_for_strict.jsonl");
        let strict_seed_contents = std::fs::read_to_string(&loose_path)
            .unwrap()
            .replace(&format!("http://127.0.0.1:{port}"), &format!("http://127.0.0.1:{sport}"));
        std::fs::write(&strict_seed_path, strict_seed_contents).unwrap();
        let mut strict_ok_req = make_pair_req(0.95, 2, Some(strict_seed_path), None);
        strict_ok_req.config.judge.as_mut().unwrap()[0].endpoint = format!("http://127.0.0.1:{sport}");
        let out_strict_ok = run_request(
            strict_ok_req,
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap();
        assert!(srequests.load(Ordering::SeqCst) > 0, "must request fresh judgements when loaded coverage < 0.95");
        assert_eq!(out_strict_ok.total_judgements, 14, "historical edges kept + 2 fresh judgements");
        assert_eq!(out_strict_ok.loaded_judgements, Some(12));
        sserver.abort();

        // 6. Missing logprob_coverage in logprobs mode fails the load loudly.
        let missing_cov_contents: String = loose_lines
            .iter()
            .map(|rec| {
                let mut obj = rec.clone();
                obj.as_object_mut().unwrap().remove("logprob_coverage");
                serde_json::to_string(&obj).unwrap()
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        std::fs::write(&missing_cov_path, missing_cov_contents).unwrap();
        requests.store(0, Ordering::SeqCst);
        let err6 = run_request(
            make_pair_req(0.75, 2, Some(missing_cov_path), None),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(err6, Error::Input(_)) && err6.to_string().contains("logprob_coverage"), "{err6:?}");
        assert_eq!(requests.load(Ordering::SeqCst), 0);

        server.abort();

        // --- Lineup (size 3, place 1 coverage 0.96, place 2 coverage 0.80 -> min 0.80) ---
        let lineup_body = serde_json::json!({
            "choices": [{
                "message": {"content": "First place is Option A\nSecond place is Option B\nThird place is Option C"},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {"token": "First place is Option "},
                        {
                            "token": "A",
                            "top_logprobs": [
                                {"token": "A", "logprob": (0.72_f64).ln()},
                                {"token": "B", "logprob": (0.16_f64).ln()},
                                {"token": "C", "logprob": (0.08_f64).ln()}
                            ]
                        },
                        {"token": "\nSecond place is Option "},
                        {
                            "token": "B",
                            "top_logprobs": [
                                {"token": "B", "logprob": (0.60_f64).ln()},
                                {"token": "C", "logprob": (0.20_f64).ln()}
                            ]
                        },
                        {"token": "\nThird place is Option "},
                        {
                            "token": "C",
                            "top_logprobs": [
                                {"token": "C", "logprob": (1.0_f64).ln()}
                            ]
                        }
                    ]
                }
            }]
        })
        .to_string();
        let (lport, lrequests, lserver) = spawn_mock(lineup_body).await;
        let lineup_loose = dir.path().join("lineup_loose.jsonl");

        let make_lineup_req = |min_cov: f64,
                               jpi: usize,
                               load: Option<PathBuf>,
                               save: Option<PathBuf>| RankRequest {
            items: vec![Item::from("A"), Item::from("B"), Item::from("C")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(true),
                deliberation_enabled: Some(false),
                lineup_size: Some(3),
                judgements_per_item: Some(jpi),
                min_logprob_coverage: Some(min_cov),
                seed: Some(4),
                retries: Some(0),
                save_successful_judgements: save,
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{lport}"),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(1),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            load_judgements: load,
            skip_probe: true,
            ..Default::default()
        };

        // Run with enough calls to cover all 6 permutations of (A, B, C).
        let lout1 = run_request(
            make_lineup_req(0.75, 40, None, Some(lineup_loose.clone())),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap();
        let lineup_saved: Vec<serde_json::Value> = std::fs::read_to_string(&lineup_loose)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lineup_saved.len(), lout1.total_judgements);
        for rec in &lineup_saved {
            let cov = rec["logprob_coverage"].as_f64().expect("lineup record must carry logprob_coverage");
            assert!((cov - 0.80).abs() < 1e-9, "lineup coverage={cov}");
        }

        // Same seed + unchanged threshold (0.75): 0 new requests (all reused).
        lrequests.store(0, Ordering::SeqCst);
        let lout2 = run_request(
            make_lineup_req(0.75, 3, Some(lineup_loose.clone()), None),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap();
        assert_eq!(lrequests.load(Ordering::SeqCst), 0, "unchanged lineup threshold should reuse");
        assert!(lout2.total_judgements > lout1.total_judgements);

        // Tighter threshold (0.90): does not reuse, sends fresh requests which fail 0.90.
        lrequests.store(0, Ordering::SeqCst);
        let lerr3 = run_request(
            make_lineup_req(0.90, 3, Some(lineup_loose), None),
            Arc::new(AtomicBool::new(false)),
            Arc::new(SilentReporter),
        )
        .await
        .unwrap_err();
        assert!(matches!(lerr3, Error::NoResults(_)), "{lerr3:?}");
        assert!(lrequests.load(Ordering::SeqCst) > 0, "tighter lineup threshold must request fresh judgements");

        lserver.abort();
    }

    #[tokio::test]
    async fn test_load_judgements_rejects_two_item_lineup_without_panic() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("two.jsonl");
        std::fs::write(
            &path,
            concat!(
                r#"{"chat_template_kwargs":null,"criterion":"Best","deliberation":false,"#,
                r#""hit_max_tokens":false,"judge_endpoint":"http://127.0.0.1:1","judge_model":"local","#,
                r#""logprobs":false,"prompt_hash":"207eb873e16d0504","provider":null,"#,
                r#""reasoning_effort":"none","refit":1,"retries_used":0,"reused":false,"#,
                r#""temperature":0.0,"items":["A","B"],"item_text_hashes":["34482beefb0cc992","b0e6004ac03e61d2"],"#,
                r#""ranking":[0,1],"place_probs":[1.0]}"#,
                "\n"
            ),
        )
        .unwrap();

        // Both reuse-enabled (deliberation=false, temp=0, reasoning=none) and
        // reuse-disabled (deliberation=true, temp=0.7) must return Error::Input
        // naming line 1 instead of panicking.
        for (deliberation, temperature) in [(false, 0.0), (true, 0.7)] {
            let req = RankRequest {
                items: vec![Item::from("A"), Item::from("B")],
                criteria: vec!["Best".into()],
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(deliberation),
                    judgements_per_item: Some(1),
                    seed: Some(4),
                    retries: Some(0),
                    judge: Some(vec![config::JudgeConfig {
                        endpoint: "http://127.0.0.1:1".into(),
                        model: "local".into(),
                        temperature: Some(temperature),
                        reasoning_effort: Some("none".into()),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                load_judgements: Some(path.clone()),
                skip_probe: true,
                ..Default::default()
            };

            let err = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
                .await
                .unwrap_err();
            assert!(matches!(err, Error::Input(_)), "deliberation={deliberation}: {err:?}");
            let msg = err.to_string();
            assert!(
                msg.contains(":1:") && msg.contains("pairwise format"),
                "deliberation={deliberation}: {msg}"
            );
        }
    }

    #[tokio::test]
    async fn test_oversized_judgements_per_item_returns_config_error_without_request() {
        // Minimum per-item count that overflows `judgements_per_item * 2`.
        let overflowing = (usize::MAX / 2) + 1;
        let req = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(overflowing),
                seed: Some(4),
                retries: Some(0),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: "http://127.0.0.1:1".into(),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };

        let err = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("overflows the judgement budget"), "{err}");
    }

    #[tokio::test]
    async fn test_unallocatable_refit_batch_returns_config_error_without_side_effects() {
        // Both judgements_per_item and judgements_per_refit are huge while the
        // budget still fits in usize: must fail cleanly as Error::Config across
        // uniform, top-heavy, and lineup modes before probing or creating save files.
        let dir = tempfile::tempdir().unwrap();
        let save_path = dir.path().join("judgements.jsonl");
        let max_non_overflowing_two = usize::MAX / 2;

        for (lineup_size, dist, batch) in [
            (2, "uniform", max_non_overflowing_two),
            (2, "top-heavy", 1_000_000_000_000),
            (3, "uniform", usize::MAX / 3),
        ] {
            let items: Vec<Item> = (0..lineup_size).map(|i| Item::from(format!("Item{i}"))).collect();
            let req = RankRequest {
                items,
                criteria: vec!["Best".into()],
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(false),
                    lineup_size: Some(lineup_size),
                    judgement_distribution: Some(dist.into()),
                    judgements_per_item: Some(batch),
                    judgements_per_refit: Some(batch),
                    save_successful_judgements: Some(save_path.clone()),
                    seed: Some(4),
                    retries: Some(0),
                    judge: Some(vec![config::JudgeConfig {
                        endpoint: "http://127.0.0.1:1".into(),
                        model: "local".into(),
                        temperature: Some(0.0),
                        reasoning_effort: Some("none".into()),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                skip_probe: true,
                ..Default::default()
            };

            let err = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
                .await
                .unwrap_err();
            assert!(matches!(err, Error::Config(_)), "lineup={lineup_size}, batch={batch}: {err:?}");
            assert!(
                err.to_string().contains("too large to allocate"),
                "lineup={lineup_size}, batch={batch}: {err}"
            );
            assert!(!save_path.exists(), "save file must not be created when refit batch check fails");
        }

        // A huge judgements_per_refit with a small budget is capped to the budget
        // by setup_run and passes startup cleanly.
        let small_budget_req = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(1),
                judgements_per_refit: Some(usize::MAX),
                seed: Some(4),
                retries: Some(0),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: "http://127.0.0.1:1".into(),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };
        assert!(
            prepare_request(small_budget_req, Arc::new(SilentReporter)).await.is_ok(),
            "huge judgements_per_refit capped by small budget must pass setup"
        );
        assert!(check_refit_batch_allocatable(100, 3).is_ok());
    }

    #[test]
    fn test_normalize_judge_weights_scales_large_and_tiny_weights() {
        assert_eq!(normalize_judge_weights(&[1e308, 1e308]), normalize_judge_weights(&[1.0, 1.0]));
        assert_eq!(
            normalize_judge_weights(&[f64::MAX, f64::MAX, f64::MAX]),
            normalize_judge_weights(&[1.0, 1.0, 1.0])
        );
        assert_eq!(normalize_judge_weights(&[1e-320, 1e-320]), vec![0.5, 0.5]);
        assert_eq!(normalize_judge_weights(&[1e308, 0.0]), vec![1.0, 0.0]);

        let large = normalize_judge_weights(&[1e308, 3e307]);
        let unit = normalize_judge_weights(&[10.0, 3.0]);
        for (a, b) in large.iter().zip(&unit) {
            assert!((a - b).abs() < 1e-12, "{large:?} vs {unit:?}");
        }

        // Every scheduled job must get an assignment when weights overflow naive sum.
        use rand::SeedableRng;
        let mut cumulative = vec![0usize; 2];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let assignments = assign_judgements_to_judges(3, &normalize_judge_weights(&[1e308, 1e308]), &mut cumulative, 3, &mut rng);
        assert_eq!(assignments.len(), 3);
        assert_eq!(cumulative.iter().sum::<usize>(), 3);
    }

    #[tokio::test]
    async fn test_large_judge_weights_do_not_overflow_or_panic_end_to_end() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct CaptureReporter(std::sync::Mutex<Vec<String>>);
        impl Reporter for CaptureReporter {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_string());
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let body = r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let resp = resp.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let reporter = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let req = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(3),
                judgements_per_refit: Some(3),
                verbose: Some(true),
                seed: Some(4),
                retries: Some(0),
                judge: Some(vec![
                    config::JudgeConfig {
                        endpoint: format!("http://127.0.0.1:{port}"),
                        model: "one".into(),
                        weight: Some(1e308),
                        temperature: Some(0.0),
                        reasoning_effort: Some("none".into()),
                        ..Default::default()
                    },
                    config::JudgeConfig {
                        endpoint: format!("http://127.0.0.1:{port}"),
                        model: "two".into(),
                        weight: Some(1e308),
                        temperature: Some(0.0),
                        reasoning_effort: Some("none".into()),
                        ..Default::default()
                    },
                ]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };

        let out = run_request(req, Arc::new(AtomicBool::new(false)), reporter.clone())
            .await
            .unwrap();
        server.abort();

        assert_eq!(out.total_judgements, 3);
        let lines = reporter.0.lock().unwrap();
        let fifty_pct_lines = lines.iter().filter(|l| l.contains("weight: 50%")).count();
        assert_eq!(fifty_pct_lines, 2, "expected both judges at 50%, got: {lines:?}");
    }

    #[tokio::test]
    async fn test_logprobs_run_survives_max_tokens_empty_and_retries_blank_reply() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct CaptureReporter(std::sync::Mutex<Vec<String>>);
        impl Reporter for CaptureReporter {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_string());
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let failures_path = dir.path().join("failures.jsonl");

        let req_num = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let req_srv = req_num.clone();
        let server = tokio::spawn(async move {
            let max_tokens_empty = serde_json::json!({
                "choices": [{
                    "message": {"content": null, "reasoning": "ran out of tokens"},
                    "finish_reason": "length"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20}
            })
            .to_string();
            let content_filtered = serde_json::json!({
                "choices": [{
                    "message": {"content": "Verdict: Option 1"},
                    "finish_reason": "content_filter"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}
            })
            .to_string();
            let transient_blank = serde_json::json!({
                "choices": [{
                    "message": {"content": ""},
                    "finish_reason": "stop"
                }]
            })
            .to_string();
            let valid_logprobs = serde_json::json!({
                "choices": [{
                    "message": {"content": "Verdict: Option 1"},
                    "finish_reason": "stop",
                    "logprobs": {
                        "content": [
                            {"token": "Verdict: Option "},
                            {
                                "token": "1",
                                "top_logprobs": [
                                    {"token": "1", "logprob": (0.8_f64).ln()},
                                    {"token": "2", "logprob": (0.2_f64).ln()}
                                ]
                            }
                        ]
                    }
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3}
            })
            .to_string();

            while let Ok((mut stream, _)) = listener.accept().await {
                let n = req_srv.fetch_add(1, Ordering::SeqCst);
                let body = match n {
                    0 => max_tokens_empty.clone(),
                    1 => content_filtered.clone(),
                    2 => transient_blank.clone(),
                    _ => valid_logprobs.clone(),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let reporter = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let req = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(true),
                deliberation_enabled: Some(true),
                judgements_per_item: Some(3),
                judgements_per_refit: Some(3),
                retries: Some(1),
                seed: Some(4),
                save_failed_judgements: Some(failures_path.clone()),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(1),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };

        let out = run_request(req, Arc::new(AtomicBool::new(false)), reporter.clone())
            .await
            .unwrap();
        server.abort();

        // Judgement 1 hit max_tokens with empty content -> logged as failure (not Fatal).
        // Judgement 2 hit content_filter with partial text and no logprobs -> logged as failure
        // (not retried, not Fatal, not parsed, tokens counted).
        // Judgement 3 got a blank stop reply -> retried once -> succeeded!
        assert_eq!(req_num.load(Ordering::SeqCst), 4);
        assert_eq!(out.total_judgements, 1);

        // Tokens from max_tokens (10+20), content_filter (10+5), and valid (10+3) are all counted.
        let totals: (u64, u64) = out.judge_tokens.values().copied().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        assert_eq!(totals, (30, 28));

        let fail_lines: Vec<serde_json::Value> = std::fs::read_to_string(&failures_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(fail_lines.len(), 2);
        assert_eq!(fail_lines[0]["hit_max_tokens"], true);
        assert_eq!(fail_lines[0]["reasoning"], "ran out of tokens");
        assert_eq!(fail_lines[1]["hit_max_tokens"], false);
        assert_eq!(fail_lines[1]["response"], "Verdict: Option 1");

        let lines = reporter.0.lock().unwrap();
        assert!(lines.iter().any(|l| l.contains("hit max_tokens on 1/3")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Unparseable responses: 2")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("Request failures:")), "{lines:?}");
    }

    #[tokio::test]
    async fn test_non_verbose_run_surfaces_real_failure_causes() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct CaptureReporter(std::sync::Mutex<Vec<String>>);
        impl Reporter for CaptureReporter {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_string());
            }
        }

        // 1. Server down (connection refused) without -v: reports connection refused, not "API key".
        let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = closed.local_addr().unwrap().port();
        drop(closed);
        let reporter = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let req = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(1),
                judgements_per_refit: Some(1),
                retries: Some(0),
                verbose: Some(false),
                seed: Some(4),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{closed_port}"),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };
        let err = run_request(req, Arc::new(AtomicBool::new(false)), reporter.clone())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NoResults(_)), "{err:?}");
        let err_msg = err.to_string();
        assert!(err_msg.contains("1 request failure"), "{err_msg}");
        assert!(err_msg.to_ascii_lowercase().contains("connection refused"), "{err_msg}");
        assert!(!err_msg.contains("API key"), "{err_msg}");
        let lines = reporter.0.lock().unwrap().clone();
        assert!(
            lines.iter().any(|l| l.contains("1 request failure") && l.to_ascii_lowercase().contains("connection refused")),
            "{lines:?}"
        );
        assert!(!lines.iter().any(|l| l.contains("API key")), "{lines:?}");

        // 2. All unparseable due to max_tokens without -v: prints max_tokens warning and reports unparseable.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let max_tok_body = r#"{"choices":[{"message":{"content":null,"reasoning":"thinking"},"finish_reason":"length"}]}"#;
        let max_tok_resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            max_tok_body.len(),
            max_tok_body
        );
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let resp = max_tok_resp.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });
        let reporter2 = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let req2 = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(true),
                judgements_per_item: Some(1),
                judgements_per_refit: Some(1),
                retries: Some(0),
                verbose: Some(false),
                seed: Some(4),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };
        let err2 = run_request(req2, Arc::new(AtomicBool::new(false)), reporter2.clone())
            .await
            .unwrap_err();
        server.abort();
        assert!(matches!(err2, Error::NoResults(_)), "{err2:?}");
        assert!(err2.to_string().contains("1 unparseable response"), "{err2}");
        let lines2 = reporter2.0.lock().unwrap().clone();
        assert!(lines2.iter().any(|l| l.contains("hit max_tokens on 1/1")), "{lines2:?}");
        assert!(!lines2.iter().any(|l| l.contains("API key")), "{lines2:?}");

        // 3. Partial failure with a 200-body provider error without -v: summary names Request failures + first error.
        let listener3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port3 = listener3.local_addr().unwrap().port();
        let req_num = Arc::new(AtomicUsize::new(0));
        let req_srv = req_num.clone();
        let server3 = tokio::spawn(async move {
            let err_body = r#"{"error":{"message":"Provider returned error","code":502}}"#;
            let ok_body = r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#;
            while let Ok((mut stream, _)) = listener3.accept().await {
                let n = req_srv.fetch_add(1, Ordering::SeqCst);
                let body = if n == 0 { err_body } else { ok_body };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });
        let reporter3 = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
        let req3 = RankRequest {
            items: vec![Item::from("A"), Item::from("B")],
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgements_per_item: Some(2),
                judgements_per_refit: Some(2),
                retries: Some(0),
                verbose: Some(false),
                seed: Some(4),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port3}"),
                    model: "local".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    concurrency: Some(1),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };
        let out3 = run_request(req3, Arc::new(AtomicBool::new(false)), reporter3.clone())
            .await
            .unwrap();
        server3.abort();
        assert_eq!(out3.total_judgements, 1);
        let lines3 = reporter3.0.lock().unwrap();
        assert!(lines3.iter().any(|l| l.contains("Request failures: 1")), "{lines3:?}");
        assert!(
            lines3.iter().any(|l| l.contains("First request error:") && l.contains("Provider returned error")),
            "{lines3:?}"
        );
    }

    #[tokio::test]
    async fn test_top_heavy_skips_persistently_failing_prompts_and_ignores_weight_zero_judge() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Spawn a mock judge that logs every received prompt body and always
        // returns an unparseable reply for ~10% of distinct prompts (chosen
        // deterministically from the prompt hash) while answering the rest.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen_prompts: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_srv = seen_prompts.clone();
        let req_count = Arc::new(AtomicUsize::new(0));
        let req_srv = req_count.clone();
        let server = tokio::spawn(async move {
            let ok_body = r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#;
            let bad_body = r#"{"choices":[{"message":{"content":"I cannot decide."},"finish_reason":"stop"}]}"#;
            while let Ok((mut stream, _)) = listener.accept().await {
                let seen_srv = seen_srv.clone();
                let req_srv = req_srv.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        let n = stream.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&buf[..pos]);
                            let content_len: usize = headers
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse().ok())?
                                })
                                .unwrap_or(0);
                            while buf.len() < pos + 4 + content_len {
                                let m = stream.read(&mut tmp).await.unwrap_or(0);
                                if m == 0 {
                                    break;
                                }
                                buf.extend_from_slice(&tmp[..m]);
                            }
                            let body_str =
                                String::from_utf8_lossy(&buf[pos + 4..pos + 4 + content_len])
                                    .to_string();
                            let h = nanojudge_core::prompt_hash(&body_str);
                            let idx = req_srv.fetch_add(1, Ordering::SeqCst);
                            seen_srv.lock().unwrap().push(body_str);
                            // Let the 20-pair uniform cold-start complete cleanly, then
                            // persistently fail ~20% of prompts by prompt hash.
                            let body = if idx >= 20 && h.is_multiple_of(5) { bad_body } else { ok_body };
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes()).await;
                            break;
                        }
                    }
                });
            }
        });

        // Configure 1 active judge (weight 1.0) + 1 retired weight-0 judge.
        // Without both fixes:
        // 1. Persistently failing prompts (h % 5 == 0) would be retried on every refit.
        // 2. The weight-0 judge would inflate the repeat cap to 2, causing the
        //    active judge to repeat identical prompts on every refit.
        let items: Vec<Item> = (0..20).map(|i| Item::from(format!("Item{i:02}"))).collect();
        let req = RankRequest {
            items,
            criteria: vec!["Best".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgement_distribution: Some("top-heavy".into()),
                selection_top_k: Some(3),
                judgements_per_item: Some(10),
                judgements_per_refit: Some(10),
                min_uniform_edges: Some(2),
                retries: Some(0),
                seed: Some(7),
                judge: Some(vec![
                    config::JudgeConfig {
                        endpoint: format!("http://127.0.0.1:{port}"),
                        model: "active".into(),
                        weight: Some(1.0),
                        temperature: Some(0.0),
                        max_tokens: Some(64),
                        concurrency: Some(4),
                        ..Default::default()
                    },
                    config::JudgeConfig {
                        endpoint: "http://127.0.0.1:1".into(),
                        model: "retired".into(),
                        weight: Some(0.0),
                        temperature: Some(0.0),
                        max_tokens: Some(64),
                        ..Default::default()
                    },
                ]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };
        let out = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
            .await
            .unwrap();
        server.abort();
        assert!(out.total_judgements > 0);

        // Skip the uniform cold-start stage (first 20 pairs = 2 edges/item);
        // every top-heavy prompt sent to the single active judge must be unique
        // (zero repeats of either succeeded or persistently failing prompts).
        let prompts = seen_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 100);
        let top_heavy_prompts = &prompts[20..];
        let unique_top_heavy: std::collections::HashSet<&String> =
            top_heavy_prompts.iter().collect();
        assert_eq!(
            unique_top_heavy.len(),
            top_heavy_prompts.len(),
            "top-heavy stage must not repeat succeeded or failing prompts with a weight-0 judge present"
        );
        // Confirm the test actually exercised persistent failures during top-heavy.
        assert!(out.total_judgements < 100, "expected some top-heavy prompts to fail");
    }

    #[tokio::test]
    async fn test_top_heavy_uneven_judge_weights_have_zero_per_judge_repeats_pairs_and_lineups() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Reproduces the 90/10 uneven-weight multi-judge scenario for both
        // pairs (lineup_size=2) and 3-way lineups (lineup_size=3): neither the
        // heavy judge (90%) nor the light judge (10%) may ever receive a repeat
        // prompt during the top-heavy stage.
        for lineup_size in [2usize, 3usize] {
            let spawn_recorder = |ok_body: &'static str| async move {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let port = listener.local_addr().unwrap().port();
                let prompts: Arc<std::sync::Mutex<Vec<String>>> =
                    Arc::new(std::sync::Mutex::new(Vec::new()));
                let prompts_srv = prompts.clone();
                let server = tokio::spawn(async move {
                    while let Ok((mut stream, _)) = listener.accept().await {
                        let prompts_srv = prompts_srv.clone();
                        tokio::spawn(async move {
                            let mut buf = Vec::new();
                            let mut tmp = [0u8; 4096];
                            loop {
                                let n = stream.read(&mut tmp).await.unwrap_or(0);
                                if n == 0 {
                                    break;
                                }
                                buf.extend_from_slice(&tmp[..n]);
                                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                    let headers = String::from_utf8_lossy(&buf[..pos]);
                                    let content_len: usize = headers
                                        .lines()
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            k.eq_ignore_ascii_case("content-length")
                                                .then(|| v.trim().parse().ok())?
                                        })
                                        .unwrap_or(0);
                                    while buf.len() < pos + 4 + content_len {
                                        let m = stream.read(&mut tmp).await.unwrap_or(0);
                                        if m == 0 {
                                            break;
                                        }
                                        buf.extend_from_slice(&tmp[..m]);
                                    }
                                    let body_str = String::from_utf8_lossy(
                                        &buf[pos + 4..pos + 4 + content_len],
                                    )
                                    .to_string();
                                    prompts_srv.lock().unwrap().push(body_str);
                                    let resp = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                        ok_body.len(),
                                        ok_body
                                    );
                                    let _ = stream.write_all(resp.as_bytes()).await;
                                    break;
                                }
                            }
                        });
                    }
                });
                (port, prompts, server)
            };

            let ok_body = if lineup_size == 2 {
                r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#
            } else {
                r#"{"choices":[{"message":{"content":"First place is Option A\nSecond place is Option B\nThird place is Option C"},"finish_reason":"stop"}]}"#
            };
            let (port_heavy, prompts_heavy, srv_heavy) = spawn_recorder(ok_body).await;
            let (port_light, prompts_light, srv_light) = spawn_recorder(ok_body).await;

            // 30 items, 200 judgements (10 refits of 20) with 90/10 judge weights.
            let items: Vec<Item> = (0..30).map(|i| Item::from(format!("Item{i:02}"))).collect();
            let req = RankRequest {
                items,
                criteria: vec!["Best".into()],
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(false),
                    judgement_distribution: Some("top-heavy".into()),
                    lineup_size: Some(lineup_size),
                    selection_top_k: Some(5),
                    judgements_per_item: Some(10),
                    judgements_per_refit: Some(20),
                    min_uniform_edges: Some(2),
                    retries: Some(0),
                    seed: Some(19),
                    judge: Some(vec![
                        config::JudgeConfig {
                            endpoint: format!("http://127.0.0.1:{port_heavy}"),
                            model: "heavy".into(),
                            weight: Some(0.9),
                            temperature: Some(0.0),
                            max_tokens: Some(64),
                            concurrency: Some(4),
                            ..Default::default()
                        },
                        config::JudgeConfig {
                            endpoint: format!("http://127.0.0.1:{port_light}"),
                            model: "light".into(),
                            weight: Some(0.1),
                            temperature: Some(0.0),
                            max_tokens: Some(64),
                            concurrency: Some(4),
                            ..Default::default()
                        },
                    ]),
                    ..Default::default()
                },
                skip_probe: true,
                ..Default::default()
            };
            let out = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
                .await
                .unwrap();
            srv_heavy.abort();
            srv_light.abort();
            assert!(out.total_judgements > 0);

            // Check that EVERY prompt sent to the heavy judge and EVERY prompt
            // sent to the light judge is unique (0% per-judge repeats).
            let heavy = prompts_heavy.lock().unwrap();
            let light = prompts_light.lock().unwrap();
            assert!(heavy.len() > light.len() * 5, "lineup_size={lineup_size}: expected ~90/10 split");
            let uniq_heavy: std::collections::HashSet<&String> = heavy.iter().collect();
            let uniq_light: std::collections::HashSet<&String> = light.iter().collect();
            assert_eq!(
                uniq_heavy.len(),
                heavy.len(),
                "lineup_size={lineup_size}: heavy judge repeated {} prompts",
                heavy.len() - uniq_heavy.len()
            );
            assert_eq!(
                uniq_light.len(),
                light.len(),
                "lineup_size={lineup_size}: light judge repeated {} prompts",
                light.len() - uniq_light.len()
            );
        }
    }

    #[tokio::test]
    async fn test_top_heavy_multi_criterion_allows_once_per_criterion_with_zero_prompt_repeats() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1 judge, 3 criteria phrasings, 4 items (only 12 ordered pairs total,
        // so 36 distinct (criterion, ordered pair) prompts). A budget of 36
        // judgements (after 4-pair cold start -> 32 top-heavy) must produce
        // zero duplicate prompts AND ask the same ordered pair across multiple
        // criterion phrasings rather than starving criteria 2 and 3.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let prompts: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let prompts_srv = prompts.clone();
        let server = tokio::spawn(async move {
            let ok_body = r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#;
            while let Ok((mut stream, _)) = listener.accept().await {
                let prompts_srv = prompts_srv.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        let n = stream.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let headers = String::from_utf8_lossy(&buf[..pos]);
                            let content_len: usize = headers
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("content-length")
                                        .then(|| v.trim().parse().ok())?
                                })
                                .unwrap_or(0);
                            while buf.len() < pos + 4 + content_len {
                                let m = stream.read(&mut tmp).await.unwrap_or(0);
                                if m == 0 {
                                    break;
                                }
                                buf.extend_from_slice(&tmp[..m]);
                            }
                            let body_str =
                                String::from_utf8_lossy(&buf[pos + 4..pos + 4 + content_len])
                                    .to_string();
                            prompts_srv.lock().unwrap().push(body_str);
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                ok_body.len(),
                                ok_body
                            );
                            let _ = stream.write_all(resp.as_bytes()).await;
                            break;
                        }
                    }
                });
            }
        });

        let items: Vec<Item> = (0..4).map(|i| Item::from(format!("Item{i}"))).collect();
        let req = RankRequest {
            items,
            criteria: vec!["CritAlpha".into(), "CritBeta".into(), "CritGamma".into()],
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judgement_distribution: Some("top-heavy".into()),
                selection_top_k: Some(1),
                judgements_per_item: Some(18),
                judgements_per_refit: Some(6),
                min_uniform_edges: Some(2),
                retries: Some(0),
                seed: Some(23),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "single".into(),
                    temperature: Some(0.0),
                    max_tokens: Some(64),
                    concurrency: Some(4),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            skip_probe: true,
            ..Default::default()
        };
        let out = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
            .await
            .unwrap();
        server.abort();
        assert_eq!(out.total_judgements, 36);

        // Every single one of the 36 (criterion, ordered pair) prompts on 4
        // items is distinct — proving the same judge evaluated every ordered
        // pair once per criterion phrasing with 0 repeats!
        let all = prompts.lock().unwrap();
        assert_eq!(all.len(), 36);
        let uniq: std::collections::HashSet<&String> = all.iter().collect();
        assert_eq!(
            uniq.len(),
            36,
            "expected all 36 distinct (criterion, ordered pair) prompts without repeats"
        );
    }

    #[tokio::test]
    async fn test_all_failed_refits_do_not_trigger_early_stop_with_loaded_judgements() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Server always replies with an unparseable verdict so every new
        // judgement fails.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let bad_body = serde_json::json!({
            "choices": [{
                "message": { "content": "I cannot decide." },
                "finish_reason": "stop"
            }]
        })
        .to_string();
        let server_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_hits_srv = server_hits.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else { break };
                let body = bad_body.clone();
                let hits = server_hits_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    hits.fetch_add(1, Ordering::Relaxed);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        let endpoint = format!("http://127.0.0.1:{port}");
        let items = vec![
            Item::new("A", "Item A text"),
            Item::new("B", "Item B text"),
            Item::new("C", "Item C text"),
        ];
        let hash_of = |t: &str| format!("{:016x}", item_hash(t));
        let ha = hash_of("Item A text");
        let hb = hash_of("Item B text");
        let hc = hash_of("Item C text");

        // Seed pairwise and 3-way lineup JSONL files where A has a moderate
        // edge over B and C — close enough to `stop_confidence` with small
        // `selection_draws = 10` that repeated re-scoring on fresh seeds would
        // fluctuate across the threshold if failed refits triggered re-scoring.
        let tmp_dir = tempfile::tempdir().unwrap();
        let seed_pairs_path = tmp_dir.path().join("seed_pairs.jsonl");
        let mut seed_lines = String::new();
        for (a, h1, b, h2, win) in [
            ("A", &ha, "B", &hb, 1.0),
            ("B", &hb, "A", &ha, 0.0),
            ("A", &ha, "C", &hc, 1.0),
            ("C", &hc, "A", &ha, 0.0),
            ("B", &hb, "C", &hc, 0.5),
            ("A", &ha, "B", &hb, 0.0),
        ] {
            let rec = serde_json::json!({
                "refit": 0,
                "judge_endpoint": endpoint,
                "judge_model": "single",
                "logprobs": false,
                "deliberation": false,
                "reasoning_effort": null,
                "provider": null,
                "chat_template_kwargs": null,
                "temperature": 0.0,
                "hit_max_tokens": false,
                "prompt_hash": "0000000000000000",
                "criterion": "Which is better?",
                "item1": a,
                "item2": b,
                "item1_text_hash": h1,
                "item2_text_hash": h2,
                "category_probs": [win, 1.0 - win],
            });
            seed_lines.push_str(&rec.to_string());
            seed_lines.push('\n');
        }
        std::fs::write(&seed_pairs_path, seed_lines).unwrap();

        let seed_lineups_path = tmp_dir.path().join("seed_lineups.jsonl");
        let mut lineup_lines = String::new();
        for ranking in [[0usize, 1, 2], [0, 2, 1], [1, 0, 2]] {
            let rec = serde_json::json!({
                "refit": 0,
                "judge_endpoint": endpoint,
                "judge_model": "single",
                "logprobs": false,
                "deliberation": false,
                "reasoning_effort": null,
                "provider": null,
                "chat_template_kwargs": null,
                "temperature": 0.0,
                "hit_max_tokens": false,
                "prompt_hash": "0000000000000000",
                "criterion": "Which is better?",
                "items": ["A", "B", "C"],
                "item_text_hashes": [&ha, &hb, &hc],
                "ranking": ranking,
                "place_probs": [1.0, 1.0],
            });
            lineup_lines.push_str(&rec.to_string());
            lineup_lines.push('\n');
        }
        std::fs::write(&seed_lineups_path, lineup_lines).unwrap();

        for (lineup_size, seed_path) in [(2usize, &seed_pairs_path), (3usize, &seed_lineups_path)] {
            let hits_before = server_hits.load(Ordering::Relaxed);
            let req = RankRequest {
                items: items.clone(),
                criteria: vec!["Which is better?".into()],
                load_judgements: Some(seed_path.clone()),
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(false),
                    judgement_distribution: Some("top-heavy".into()),
                    selection_top_k: Some(1),
                    selection_draws: Some(10),
                    stop_confidence: Some(0.80),
                    lineup_size: Some(lineup_size),
                    judgements_per_item: Some(30),
                    judgements_per_refit: Some(1),
                    min_uniform_edges: Some(1),
                    retries: Some(0),
                    seed: Some(7),
                    judge: Some(vec![config::JudgeConfig {
                        endpoint: endpoint.clone(),
                        model: "single".into(),
                        temperature: Some(0.0),
                        max_tokens: Some(64),
                        concurrency: Some(1),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                skip_probe: true,
                ..Default::default()
            };
            let err = run_request(req, Arc::new(AtomicBool::new(false)), Arc::new(SilentReporter))
                .await
                .unwrap_err();
            assert!(
                matches!(err, Error::NoResults(_)),
                "lineup_size={lineup_size}: expected Error::NoResults when every new judgement fails, got {err:?}"
            );
            let hits_sent = server_hits.load(Ordering::Relaxed) - hits_before;
            let expected_budget = (30 * 3usize).div_ceil(lineup_size);
            assert_eq!(
                hits_sent, expected_budget,
                "lineup_size={lineup_size}: expected all {expected_budget} refits to run without premature early stop"
            );
        }
        server.abort();
    }

    #[tokio::test]
    async fn test_exhausted_request_retries_are_included_in_reported_total() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        struct CaptureReporter(std::sync::Mutex<Vec<String>>);
        impl Reporter for CaptureReporter {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, _text: &str) {}
        }

        async fn run_mode(lineup_size: usize, ok_content: &'static str) -> (Vec<String>, usize) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_server = hits.clone();
            let server = tokio::spawn(async move {
                // First request succeeds immediately (0 retries); subsequent
                // requests fail with HTTP 500 (initial attempt + 1 exhausted retry).
                let ok_body = serde_json::json!({
                    "choices": [{
                        "message": { "content": ok_content },
                        "finish_reason": "stop"
                    }]
                })
                .to_string();
                let ok_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ok_body}",
                    ok_body.len()
                );
                let err_resp = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndown";
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let idx = hits_server.fetch_add(1, Ordering::SeqCst);
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let resp = if idx == 0 { ok_resp.as_str() } else { err_resp };
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            });

            let reporter = Arc::new(CaptureReporter(std::sync::Mutex::new(Vec::new())));
            let items: Vec<Item> = ["A", "B", "C"]
                .iter()
                .map(|n| Item::new(*n, format!("item:{n}")))
                .collect();
            let req = RankRequest {
                items,
                criteria: vec!["Which is better?".into()],
                config: config::NanojudgeConfig {
                    logprobs: Some(false),
                    deliberation_enabled: Some(false),
                    judgement_distribution: Some("uniform".into()),
                    lineup_size: Some(lineup_size),
                    // Budget = ceil(jpi * 3 / lineup_size) = 2 for both (2, 1) and (3, 2).
                    judgements_per_item: Some(if lineup_size == 2 { 1 } else { 2 }),
                    judgements_per_refit: Some(2),
                    retries: Some(1),
                    seed: Some(1),
                    judge: Some(vec![config::JudgeConfig {
                        endpoint: format!("http://127.0.0.1:{port}"),
                        model: "single".into(),
                        // Non-zero temperature in text mode disables prompt reuse
                        // so the second judgement always hits the mock server.
                        temperature: Some(0.5),
                        max_tokens: Some(64),
                        concurrency: Some(1),
                        reasoning_effort: Some("none".into()),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
                skip_probe: true,
                ..Default::default()
            };

            run_request(req, Arc::new(AtomicBool::new(false)), reporter.clone())
                .await
                .unwrap();
            server.abort();
            (reporter.0.lock().unwrap().clone(), hits.load(Ordering::SeqCst))
        }

        let ((pair_lines, pair_hits), (lineup_lines, lineup_hits)) = tokio::join!(
            run_mode(2, "Verdict: Option 1"),
            run_mode(3, "1st: Option A\n2nd: Option B\n3rd: Option C"),
        );

        for (label, lines, hits) in [
            ("pair", pair_lines, pair_hits),
            ("lineup", lineup_lines, lineup_hits),
        ] {
            assert_eq!(hits, 3, "{label}: expected 1 success + 2 failed attempts");
            assert!(
                lines.iter().any(|l| l == "Request retries: 1"),
                "{label}: expected 'Request retries: 1' in {lines:?}"
            );
            assert!(
                lines.iter().any(|l| l == "Request failures: 1"),
                "{label}: expected 'Request failures: 1' in {lines:?}"
            );
        }
    }
}
