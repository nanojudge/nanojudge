use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use nanojudge_core::{
    constants::MAX_LINEUP_SIZE,
    criterion_hash, judge_hash, lineup_verdict_to_edges, run_scoring, Edge, JudgeInfo,
    LineupVerdict, ScoringOptions,
};

use crate::args::ScoreArgs;
use crate::Error;
use crate::output::RankingOutput;
use crate::rank::{temper_edges_in_place, temper_verdict};
use crate::report::Reporter;
use crate::resolve::{DEFAULT_VERDICT_TEMPERATURE_DELIBERATION, DEFAULT_VERDICT_TEMPERATURE_NO_DELIBERATION};
use crate::{
    DEFAULT_BIAS_PRIOR, DEFAULT_BIAS_PRIOR_TAU2, DEFAULT_CONFIDENCE_LEVEL, DEFAULT_PRIOR_TAU2,
    DEFAULT_REGULARIZATION_STRENGTH,
};

/// Lineup JSONL records (`items`/`ranking`/`place_probs`) are only valid for
/// 3 or more items; 2-item judgements use the pairwise (`item1`/`item2`/`category_probs`) shape.
const MIN_LINEUP_RECORD_SIZE: usize = 3;

/// Programmatic scoring options for [`run_file`] and [`run_reader`].
#[derive(Debug, Default, Clone)]
pub struct ScoreOptions {
    pub confidence_level: Option<f64>,
    pub regularization_strength: Option<f64>,
    pub prior_tau2: Option<f64>,
    pub bias_prior_tau2: Option<f64>,
    pub bias_prior: Option<f64>,
    pub verdict_temperature: Option<f64>,
    /// Per-judge verdict temperature overrides keyed by `MODEL@ENDPOINT`.
    pub judge_verdict_temperatures: HashMap<String, f64>,
}

pub fn run(args: ScoreArgs, reporter: &dyn Reporter) -> crate::Result<RankingOutput> {
    let mut judge_verdict_temperatures: HashMap<String, f64> = HashMap::new();
    for spec in &args.judge_verdict_temperature {
        let eq_pos = spec.rfind('=').ok_or_else(|| {
            Error::Config(format!("invalid --judge-verdict-temperature: expected MODEL@ENDPOINT=TEMPERATURE, got: {spec}"))
        })?;
        let key = &spec[..eq_pos];
        if !key.contains('@') {
            return Err(Error::Config(format!("invalid --judge-verdict-temperature: expected MODEL@ENDPOINT=TEMPERATURE, got: {spec}")));
        }
        let value: f64 = spec[eq_pos + 1..].parse().map_err(|_| {
            Error::Config(format!("invalid temperature in --judge-verdict-temperature: {spec}"))
        })?;
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::Config(format!("judge-verdict-temperature {key}: {value} must be finite and > 0")));
        }
        if judge_verdict_temperatures.contains_key(key) {
            return Err(Error::Config(format!("--judge-verdict-temperature {key} specified more than once")));
        }
        judge_verdict_temperatures.insert(key.to_string(), value);
    }

    run_file(
        &args.file,
        ScoreOptions {
            confidence_level: args.confidence_level,
            regularization_strength: args.regularization_strength,
            prior_tau2: args.prior_tau2,
            bias_prior_tau2: args.bias_prior_tau2,
            bias_prior: args.bias_prior,
            verdict_temperature: args.verdict_temperature,
            judge_verdict_temperatures,
        },
        reporter,
    )
}

/// Score a saved JSONL judgements file with programmatic [`ScoreOptions`].
pub fn run_file(
    path: &Path,
    opts: ScoreOptions,
    reporter: &dyn Reporter,
) -> crate::Result<RankingOutput> {
    if !path.exists() {
        return Err(Error::Io(format!("File not found: {}", path.display())));
    }
    let validated = validate_score_options(&opts)?;
    let loaded = load_edges(
        path,
        opts.verdict_temperature,
        &opts.judge_verdict_temperatures,
        None,
        false,
        reporter,
    )?;
    score_loaded_edges(loaded, opts, validated, reporter)
}

/// Score saved JSONL judgements from any in-memory reader (e.g. `Cursor`, `&[u8]`).
pub fn run_reader(
    reader: impl BufRead,
    opts: ScoreOptions,
    reporter: &dyn Reporter,
) -> crate::Result<RankingOutput> {
    let validated = validate_score_options(&opts)?;
    let loaded = load_edges_from_reader(
        reader,
        Path::new("<input>"),
        opts.verdict_temperature,
        &opts.judge_verdict_temperatures,
        None,
        false,
        reporter,
    )?;
    score_loaded_edges(loaded, opts, validated, reporter)
}

struct ValidatedScoreOptions {
    bias_prior_logit: f64,
    confidence_level: f64,
    regularization_strength: f64,
    prior_tau2: f64,
    bias_prior_tau2: f64,
}

fn validate_score_options(opts: &ScoreOptions) -> crate::Result<ValidatedScoreOptions> {
    let bias_prior = opts.bias_prior.unwrap_or(DEFAULT_BIAS_PRIOR);
    if !bias_prior.is_finite() || bias_prior <= 0.0 || bias_prior >= 1.0 {
        return Err(Error::Config("bias-prior must be greater than 0.0 and less than 1.0".into()));
    }
    let bias_prior_logit = (bias_prior / (1.0 - bias_prior)).ln();

    let confidence_level = opts.confidence_level.unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(Error::Config(format!("confidence-level={confidence_level}, must be between 0.0 and 1.0 (exclusive)")));
    }
    let regularization_strength = opts.regularization_strength.unwrap_or(DEFAULT_REGULARIZATION_STRENGTH);
    if !regularization_strength.is_finite() || regularization_strength <= 0.0 {
        return Err(Error::Config(format!("regularization-strength={regularization_strength}, must be finite and > 0")));
    }
    let prior_tau2 = opts.prior_tau2.unwrap_or(DEFAULT_PRIOR_TAU2);
    if !prior_tau2.is_finite() || prior_tau2 <= 0.0 {
        return Err(Error::Config(format!("prior-tau2={prior_tau2}, must be finite and > 0")));
    }
    let bias_prior_tau2 = opts.bias_prior_tau2.unwrap_or(DEFAULT_BIAS_PRIOR_TAU2);
    if !bias_prior_tau2.is_finite() || bias_prior_tau2 <= 0.0 {
        return Err(Error::Config(format!("bias-prior-tau2={bias_prior_tau2}, must be finite and > 0")));
    }

    if let Some(t) = opts.verdict_temperature
        && (!t.is_finite() || t <= 0.0)
    {
        return Err(Error::Config(format!("verdict-temperature={t}, must be finite and > 0")));
    }

    for (key, &value) in &opts.judge_verdict_temperatures {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::Config(format!(
                "judge-verdict-temperature {key}: {value} must be finite and > 0"
            )));
        }
    }

    Ok(ValidatedScoreOptions {
        bias_prior_logit,
        confidence_level,
        regularization_strength,
        prior_tau2,
        bias_prior_tau2,
    })
}

#[allow(clippy::type_complexity)]
fn score_loaded_edges(
    loaded: (Vec<Edge>, Vec<usize>, Vec<String>, Vec<u64>, Vec<String>, Vec<String>, usize, bool, HashMap<u64, f64>, Vec<String>, Vec<serde_json::Value>),
    opts: ScoreOptions,
    validated: ValidatedScoreOptions,
    reporter: &dyn Reporter,
) -> crate::Result<RankingOutput> {
    let ValidatedScoreOptions {
        bias_prior_logit,
        confidence_level,
        regularization_strength,
        prior_tau2,
        bias_prior_tau2,
    } = validated;
    let (edges, _, item_names, judge_ids, judge_display_names, judge_flag_keys, total_judgements, logprobs_mode, judge_temps_used, item_hashes, _) =
        loaded;

    if edges.is_empty() {
        return Err(Error::Input("No valid judgements found in the file".into()));
    }

    for spec_key in opts.judge_verdict_temperatures.keys() {
        if !judge_flag_keys.contains(spec_key) {
            return Err(Error::Config(format!(
                "judge-verdict-temperature {spec_key} does not match any judge in the file (judges found: {})",
                judge_flag_keys.join(", ")
            )));
        }
    }

    let first_temp = judge_temps_used[&judge_ids[0]];
    let all_same = judge_temps_used.values().all(|&t| t == first_temp);
    if all_same {
        reporter.line(&format!("Verdict temperature: {first_temp}"));
    } else {
        reporter.line("Verdict temperatures:");
        for (i, &jid) in judge_ids.iter().enumerate() {
            reporter.line(&format!("  {}: {}", judge_display_names[i], judge_temps_used[&jid]));
        }
    }

    let item_ids: Vec<i64> = (0..item_names.len() as i64).collect();

    let judge_info = JudgeInfo {
        judge_ids: judge_ids.clone(),
        logprobs_mode,
    };

    let scoring_result = run_scoring(
        &item_ids,
        &edges,
        &ScoringOptions {
            confidence_level,
            selection_sharpness: None,
            selection_top_k: 1,
            selection_cutoff: 0.0,
            selection_draws: 1,
            selection_seed: 0,
            regularization_strength,
            prior_tau2,
            bias_prior_tau2,
            bias_prior_logit,
        },
        &judge_info,
    );

    let mut edge_counts = vec![0usize; item_names.len()];
    for e in &edges {
        edge_counts[e.item1 as usize] += 1;
        edge_counts[e.item2 as usize] += 1;
    }

    let judge_names: HashMap<u64, String> = judge_ids.iter()
        .zip(judge_display_names.iter())
        .map(|(&id, name)| (id, name.clone()))
        .collect();

    Ok(RankingOutput {
        scoring: scoring_result,
        item_names,
        item_hashes,
        edge_counts,
        total_judgements,
        loaded_judgements: None,
        confidence_level,
        judge_names,
        judge_tokens: HashMap::new(),
        judge_avg_wall_time: HashMap::new(),
        interim_rankings: None,
    })
}

struct EdgeTempResolver<'a> {
    per_judge: &'a HashMap<String, f64>,
    global: Option<f64>,
    deliberation_seen: HashMap<u64, (bool, usize)>,
    path: &'a Path,
}

impl<'a> EdgeTempResolver<'a> {
    fn new(
        per_judge: &'a HashMap<String, f64>,
        global: Option<f64>,
        path: &'a Path,
    ) -> Self {
        Self {
            per_judge,
            global,
            deliberation_seen: HashMap::new(),
            path,
        }
    }

    fn resolve(
        &mut self,
        judge_model: &str,
        judge_endpoint: &str,
        judge_id: u64,
        record: &serde_json::Value,
        line_num: usize,
    ) -> crate::Result<f64> {
        let judge_key = format!("{judge_model}@{judge_endpoint}");
        if let Some(&t) = self.per_judge.get(&judge_key) {
            return Ok(t);
        }
        if let Some(t) = self.global {
            return Ok(t);
        }
        let deliberation = match record["deliberation"].as_bool() {
            Some(b) => b,
            None => {
                return Err(Error::Input(format!(
                    "{}:{}: missing deliberation field (required to infer default verdict temperature; pass --verdict-temperature to set explicitly)",
                    self.path.display(), line_num
                )));
            }
        };
        if let Some(&(prev_deliberation, first_line)) = self.deliberation_seen.get(&judge_id) {
            if deliberation != prev_deliberation {
                return Err(Error::Input(format!(
                    "{}:{}: judge {judge_model}@{judge_endpoint} has deliberation={deliberation}, but line {first_line} had deliberation={prev_deliberation}",
                    self.path.display(), line_num
                )));
            }
        } else {
            self.deliberation_seen.insert(judge_id, (deliberation, line_num));
        }
        Ok(if deliberation {
            DEFAULT_VERDICT_TEMPERATURE_DELIBERATION
        } else {
            DEFAULT_VERDICT_TEMPERATURE_NO_DELIBERATION
        })
    }
}

/// Reject a file that mixes `logprobs: true` and `logprobs: false` records.
fn check_logprobs_consistency(
    seen: &mut Option<(bool, usize)>,
    line_logprobs: bool,
    path: &Path,
    line_num: usize,
) -> crate::Result<()> {
    if let Some((prev, first_line)) = *seen {
        if line_logprobs != prev {
            return Err(Error::Input(format!(
                "{}:{}: mixed logprobs modes in file (logprobs={line_logprobs}, but line {first_line} had logprobs={prev})",
                path.display(), line_num
            )));
        }
    } else {
        *seen = Some((line_logprobs, line_num));
    }
    Ok(())
}

/// `expected_lineup_size`: when `Some(k)`, every record must describe a
/// `k`-item judgement (pairwise = 2); a differing size is a hard error. This is
/// how `rank --load-judgements` enforces "loaded file must match the run's
/// lineup size". `None` (the `score` path) accepts any mix of sizes unchanged.
///
/// `keep_records`: when `false`, each line's JSON object is dropped as soon as
/// its edges are extracted so `score` (and `rank` runs with no prompt reuse) do
/// not retain every record in memory. When `true`, the returned `Vec` holds
/// each judgement's record (aligned with the judgement indices in `Vec<usize>`)
/// with `"prompt"` stripped, since reuse matches by `prompt_hash` and never
/// reads saved prompt text.
#[allow(clippy::type_complexity)]
pub(crate) fn load_edges(
    path: &Path,
    global_verdict_temperature: Option<f64>,
    per_judge_verdict_temperatures: &HashMap<String, f64>,
    expected_lineup_size: Option<usize>,
    keep_records: bool,
    reporter: &dyn Reporter,
) -> crate::Result<(Vec<Edge>, Vec<usize>, Vec<String>, Vec<u64>, Vec<String>, Vec<String>, usize, bool, HashMap<u64, f64>, Vec<String>, Vec<serde_json::Value>)> {
    crate::jsonl::with_shared_reader(path, |reader| {
        load_edges_from_reader(
            reader,
            path,
            global_verdict_temperature,
            per_judge_verdict_temperatures,
            expected_lineup_size,
            keep_records,
            reporter,
        )
    })
}

#[allow(clippy::type_complexity)]
fn load_edges_from_reader(
    reader: impl BufRead,
    path: &Path,
    global_verdict_temperature: Option<f64>,
    per_judge_verdict_temperatures: &HashMap<String, f64>,
    expected_lineup_size: Option<usize>,
    keep_records: bool,
    reporter: &dyn Reporter,
) -> crate::Result<(Vec<Edge>, Vec<usize>, Vec<String>, Vec<u64>, Vec<String>, Vec<String>, usize, bool, HashMap<u64, f64>, Vec<String>, Vec<serde_json::Value>)> {

    let mut item_to_id: HashMap<String, i64> = HashMap::new();
    let mut item_names: Vec<String> = Vec::new();
    let mut item_keys: Vec<String> = Vec::new();
    let mut judge_id_set: Vec<u64> = Vec::new();
    let mut judge_display_names: Vec<String> = Vec::new();
    let mut judge_flag_keys: Vec<String> = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();
    let mut edge_judgements: Vec<usize> = Vec::new();
    let mut judgement_records: Vec<serde_json::Value> = Vec::new();
    let mut total_judgements: usize = 0;
    let mut logprobs_mode: Option<(bool, usize)> = None;
    let mut temp_resolver = EdgeTempResolver::new(
        per_judge_verdict_temperatures,
        global_verdict_temperature,
        path,
    );
    let mut judge_temps_used: HashMap<u64, f64> = HashMap::new();
    let mut line_num: usize = 0;

    for line_result in reader.lines() {
        line_num += 1;
        let line = line_result
            .map_err(|e| Error::Io(format!("{}:{}: read error: {e}", path.display(), line_num)))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let mut record: serde_json::Value = serde_json::from_str(line)
            .map_err(|e| Error::Input(format!("{}:{}: invalid JSON: {e}", path.display(), line_num)))?;

        let judge_model = record["judge_model"].as_str()
            .ok_or_else(|| Error::Input(format!("{}:{}: missing judge_model", path.display(), line_num)))?;
        let judge_endpoint = record["judge_endpoint"].as_str()
            .ok_or_else(|| Error::Input(format!("{}:{}: missing judge_endpoint", path.display(), line_num)))?;
        let judge_id = judge_hash(judge_endpoint, judge_model);

        let line_logprobs = match record["logprobs"].as_bool() {
            Some(b) => b,
            None => {
                reporter.line(&format!("Warning: {}:{}: missing logprobs, skipping", path.display(), line_num));
                continue;
            }
        };

        if let Some(items_arr) = record["items"].as_array() {
            // Lineup record (3..=MAX_LINEUP_SIZE items; 2-item judgements use pairwise format)
            if items_arr.len() == 2 {
                if let Some(expected) = expected_lineup_size
                    && expected != 2
                {
                    return Err(Error::Input(format!(
                        "{}:{}: file has a 2-item lineup judgement but this run uses lineup size {}; a loaded file must match the run's lineup size",
                        path.display(), line_num, expected
                    )));
                }
                return Err(Error::Input(format!(
                    "{}:{}: 2-item judgements must use pairwise format (item1, item2, category_probs), not lineup format",
                    path.display(), line_num
                )));
            }
            let (ranking_arr, place_probs_arr) = match (record["ranking"].as_array(), record["place_probs"].as_array()) {
                (Some(r), Some(p)) => (r, p),
                _ => {
                    reporter.line(&format!("Warning: {}:{}: lineup record missing ranking/place_probs, skipping", path.display(), line_num));
                    continue;
                }
            };

            if ranking_arr.len() != items_arr.len() || place_probs_arr.len() + 1 != items_arr.len() {
                reporter.line(&format!("Warning: {}:{}: items/ranking/place_probs length mismatch, skipping", path.display(), line_num));
                continue;
            }
            if !(MIN_LINEUP_RECORD_SIZE..=MAX_LINEUP_SIZE).contains(&items_arr.len()) {
                reporter.line(&format!("Warning: {}:{}: lineup size {} out of range ({}..={}), skipping", path.display(), line_num, items_arr.len(), MIN_LINEUP_RECORD_SIZE, MAX_LINEUP_SIZE));
                continue;
            }
            if let Some(expected) = expected_lineup_size
                && items_arr.len() != expected
            {
                return Err(Error::Input(format!(
                    "{}:{}: file has a {}-item lineup judgement but this run uses lineup size {}; a loaded file must match the run's lineup size",
                    path.display(), line_num, items_arr.len(), expected
                )));
            }

            let ranking: Vec<usize> = ranking_arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| Error::Input(format!("{}:{}: non-integer ranking entry", path.display(), line_num)))
                })
                .collect::<crate::Result<_>>()?;
            let place_probs: Vec<f64> = place_probs_arr
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| Error::Input(format!("{}:{}: non-numeric place_probs entry", path.display(), line_num)))
                })
                .collect::<crate::Result<_>>()?;

            let mut placed = vec![false; ranking.len()];
            let is_permutation = ranking.iter().all(|&i| i < placed.len() && !std::mem::replace(&mut placed[i], true));
            if !is_permutation || place_probs.iter().any(|p| !(0.0..=1.0).contains(p)) {
                reporter.line(&format!("Warning: {}:{}: invalid lineup verdict, skipping", path.display(), line_num));
                continue;
            }
            let verdict = LineupVerdict { ranking, place_probs };

            let hashes: Vec<&str> = match record.get("item_text_hashes") {
                Some(v) => match v.as_array() {
                    Some(arr) if arr.len() == items_arr.len() => {
                        match arr.iter().map(|v| v.as_str()).collect::<Option<Vec<&str>>>() {
                            Some(h) => h,
                            None => return Err(Error::Input(format!("{}:{}: non-string item_text_hashes entry", path.display(), line_num))),
                        }
                    }
                    Some(_) => return Err(Error::Input(format!("{}:{}: item_text_hashes length mismatch", path.display(), line_num))),
                    None => return Err(Error::Input(format!("{}:{}: malformed item_text_hashes", path.display(), line_num))),
                },
                None => return Err(Error::Input(format!("{}:{}: missing item_text_hashes", path.display(), line_num))),
            };

            let keys_and_names: Vec<(String, &str)> = items_arr
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let name = v.as_str()
                        .ok_or_else(|| Error::Input(format!("{}:{}: non-string item name", path.display(), line_num)))?;
                    Ok((format!("h:{}", hashes[i]), name))
                })
                .collect::<crate::Result<_>>()?;

            let mut has_dup = false;
            for (i, (a, _)) in keys_and_names.iter().enumerate() {
                for (b, _) in &keys_and_names[i + 1..] {
                    if a == b { has_dup = true; break; }
                }
                if has_dup { break; }
            }
            if has_dup {
                reporter.line(&format!("Warning: {}:{}: lineup contains duplicate items after identity resolution, skipping", path.display(), line_num));
                continue;
            }

            let item_ids: Vec<i64> = keys_and_names.iter().map(|(key, name)| {
                get_or_insert_item(&mut item_to_id, &mut item_names, &mut item_keys, key, name)
            }).collect();

            let edge_temp = temp_resolver.resolve(
                judge_model, judge_endpoint, judge_id, &record, line_num,
            )?;
            judge_temps_used.entry(judge_id).or_insert(edge_temp);

            if !judge_id_set.contains(&judge_id) {
                judge_id_set.push(judge_id);
                judge_display_names.push(format!("{judge_model} @ {judge_endpoint}"));
                judge_flag_keys.push(format!("{judge_model}@{judge_endpoint}"));
            }
            check_logprobs_consistency(&mut logprobs_mode, line_logprobs, path, line_num)?;

            let criterion_id = record
                .get("criterion")
                .and_then(|v| v.as_str())
                .map(criterion_hash)
                .unwrap_or(0);
            let mut lineup_edges = lineup_verdict_to_edges(&item_ids, &verdict, judge_id);
            for e in &mut lineup_edges {
                e.criterion_id = criterion_id;
            }
            temper_edges_in_place(&mut lineup_edges, edge_temp);
            edge_judgements.extend(std::iter::repeat_n(total_judgements, lineup_edges.len()));
            edges.extend(lineup_edges);
            if keep_records {
                if let Some(obj) = record.as_object_mut() {
                    obj.remove("prompt");
                }
                judgement_records.push(record);
            }
            total_judgements += 1;
        } else if record.get("item1").is_some() {
            // Pairwise record
            if let Some(expected) = expected_lineup_size
                && expected != 2
            {
                return Err(Error::Input(format!(
                    "{}:{}: file has a pairwise (2-item) judgement but this run uses lineup size {}; a loaded file must match the run's lineup size",
                    path.display(), line_num, expected
                )));
            }
            let item1_name = record["item1"].as_str()
                .ok_or_else(|| Error::Input(format!("{}:{}: missing item1", path.display(), line_num)))?;
            let item2_name = record["item2"].as_str()
                .ok_or_else(|| Error::Input(format!("{}:{}: missing item2", path.display(), line_num)))?;

            let category_probs_arr = match record["category_probs"].as_array() {
                Some(arr) => arr,
                None => {
                    reporter.line(&format!("Warning: {}:{}: pairwise record missing category_probs, skipping", path.display(), line_num));
                    continue;
                }
            };
            if category_probs_arr.len() != 2 {
                reporter.line(&format!("Warning: {}:{}: category_probs must have exactly 2 elements, skipping", path.display(), line_num));
                continue;
            }

            let probs: [f64; 2] = [
                category_probs_arr[0].as_f64()
                    .ok_or_else(|| Error::Input(format!("{}:{}: non-numeric category_probs", path.display(), line_num)))?,
                category_probs_arr[1].as_f64()
                    .ok_or_else(|| Error::Input(format!("{}:{}: non-numeric category_probs", path.display(), line_num)))?,
            ];

            let sum = probs[0] + probs[1];
            if !sum.is_finite()
                || probs[0] < 0.0
                || probs[1] < 0.0
                || (sum - 1.0).abs() > 1e-6
            {
                reporter.line(&format!("Warning: {}:{}: invalid category_probs {:?}, skipping", path.display(), line_num, probs));
                continue;
            }
            let probs = [probs[0] / sum, probs[1] / sum];

            let key1 = match record.get("item1_text_hash") {
                Some(v) => match v.as_str() {
                    Some(h) => format!("h:{h}"),
                    None => return Err(Error::Input(format!("{}:{}: malformed item1_text_hash", path.display(), line_num))),
                },
                None => return Err(Error::Input(format!("{}:{}: missing item1_text_hash", path.display(), line_num))),
            };
            let key2 = match record.get("item2_text_hash") {
                Some(v) => match v.as_str() {
                    Some(h) => format!("h:{h}"),
                    None => return Err(Error::Input(format!("{}:{}: malformed item2_text_hash", path.display(), line_num))),
                },
                None => return Err(Error::Input(format!("{}:{}: missing item2_text_hash", path.display(), line_num))),
            };
            if key1 == key2 {
                reporter.line(&format!("Warning: {}:{}: pairwise items resolve to same identity, skipping", path.display(), line_num));
                continue;
            }

            let id1 = get_or_insert_item(&mut item_to_id, &mut item_names, &mut item_keys, &key1, item1_name);
            let id2 = get_or_insert_item(&mut item_to_id, &mut item_names, &mut item_keys, &key2, item2_name);

            let edge_temp = temp_resolver.resolve(
                judge_model, judge_endpoint, judge_id, &record, line_num,
            )?;
            judge_temps_used.entry(judge_id).or_insert(edge_temp);

            if !judge_id_set.contains(&judge_id) {
                judge_id_set.push(judge_id);
                judge_display_names.push(format!("{judge_model} @ {judge_endpoint}"));
                judge_flag_keys.push(format!("{judge_model}@{judge_endpoint}"));
            }
            check_logprobs_consistency(&mut logprobs_mode, line_logprobs, path, line_num)?;

            let criterion_id = record
                .get("criterion")
                .and_then(|v| v.as_str())
                .map(criterion_hash)
                .unwrap_or(0);
            let tempered = temper_verdict(probs, edge_temp);
            edges.push(Edge::new(id1, id2, tempered, judge_id).with_criterion(criterion_id));
            edge_judgements.push(total_judgements);
            if keep_records {
                if let Some(obj) = record.as_object_mut() {
                    obj.remove("prompt");
                }
                judgement_records.push(record);
            }
            total_judgements += 1;
        } else {
            reporter.line(&format!("Warning: {}:{}: unrecognized record format, skipping", path.display(), line_num));
        }
    }

    // Sort items by identity key so the internal index assignment is
    // deterministic regardless of JSONL record order, matching the
    // hash-sorted order used by `rank`.
    let n = item_names.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| item_keys[a].cmp(&item_keys[b]));

    let mut remap = vec![0i64; n];
    let mut sorted_names = Vec::with_capacity(n);
    let mut sorted_hash_keys = Vec::with_capacity(n);
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id as i64;
        sorted_names.push(item_names[old_id].clone());
        // Identity keys are always "h:{hash}" (see get_or_insert callers). Hand
        // back the bare hash, in the same order as the returned names/edges, so
        // `rank` can match loaded items against its own text_hashes.
        sorted_hash_keys.push(
            item_keys[old_id]
                .strip_prefix("h:")
                .expect("item identity key is always h:-prefixed")
                .to_string(),
        );
    }
    for edge in &mut edges {
        edge.item1 = remap[edge.item1 as usize];
        edge.item2 = remap[edge.item2 as usize];
    }

    let logprobs_mode = logprobs_mode.map(|(b, _)| b).unwrap_or(false);
    Ok((edges, edge_judgements, sorted_names, judge_id_set, judge_display_names, judge_flag_keys, total_judgements, logprobs_mode, judge_temps_used, sorted_hash_keys, judgement_records))
}

fn get_or_insert_item(
    map: &mut HashMap<String, i64>,
    names: &mut Vec<String>,
    keys: &mut Vec<String>,
    key: &str,
    display_name: &str,
) -> i64 {
    if let Some(&id) = map.get(key) {
        id
    } else {
        let id = names.len() as i64;
        map.insert(key.to_string(), id);
        names.push(display_name.to_string());
        keys.push(key.to_string());
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::SilentReporter;
    use std::io::Write;

    fn write_jsonl(lines: &[&str]) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        for line in lines {
            writeln!(f, "{}", line).unwrap();
        }
        f
    }

    #[test]
    fn test_load_pairwise_edges() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"B","item2":"C","item1_text_hash":"b0e6004ac03e61d2","item2_text_hash":"9188835ed6d49e09","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, judges, _, _, total, logprobs, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(edges.len(), 2);
        assert_eq!(names, vec!["A", "C", "B"]);
        assert_eq!(judges.len(), 1);
        assert_eq!(total, 2);
        assert!(logprobs);
        assert!((edges[0].category_probs[0] - 0.7).abs() < 1e-9);
    }

    #[test]
    fn test_hash_keys_align_with_names() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"B","item2":"C","item1_text_hash":"b0e6004ac03e61d2","item2_text_hash":"9188835ed6d49e09","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (_, _, names, _, _, _, _, _, _, hash_keys, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        // Names come back hash-sorted (A, C, B); the hash keys must be in that
        // same order and bare (no "h:" prefix), so an index into one indexes the
        // other. This is what `rank` relies on to remap loaded items.
        assert_eq!(names, vec!["A", "C", "B"]);
        assert_eq!(
            hash_keys,
            vec!["34482beefb0cc992", "9188835ed6d49e09", "b0e6004ac03e61d2"]
        );
    }

    #[test]
    fn test_load_lineup_edges() {
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["X","Y","Z"],"item_text_hashes":["1e53ad202eec08bb","aed6adde9f66ae60","efbff0fd345d4a0d"],"ranking":[0,1,2],"place_probs":[0.9,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(names, vec!["X", "Y", "Z"]);
        assert_eq!(total, 1);
        assert_eq!(edges.len(), 3);
        let y_vs_z = edges.iter().find(|e| (e.item1, e.item2) == (1, 2)).unwrap();
        assert!((y_vs_z.category_probs[0] - 0.8).abs() < 1e-9);
    }

    #[test]
    fn test_load_lineup_certain_first_place_keeps_lower_pair() {
        // X is certain 1st; the Y-vs-Z pick on the 2nd-place line must still
        // become an edge.
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["X","Y","Z"],"item_text_hashes":["1e53ad202eec08bb","aed6adde9f66ae60","efbff0fd345d4a0d"],"ranking":[0,1,2],"place_probs":[1.0,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, _, _, _, _, _, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(edges.len(), 3);
        let y_vs_z = edges.iter().find(|e| (e.item1, e.item2) == (1, 2)).unwrap();
        assert!((y_vs_z.category_probs[0] - 0.8).abs() < 1e-9);
    }

    #[test]
    fn test_load_lineup_tempers_each_edge() {
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["X","Y","Z"],"item_text_hashes":["1e53ad202eec08bb","aed6adde9f66ae60","efbff0fd345d4a0d"],"ranking":[0,1,2],"place_probs":[1.0,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, _, _, _, _, _, _, _, _, _) = load_edges(f.path(), Some(4.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        let y_vs_z = edges.iter().find(|e| (e.item1, e.item2) == (1, 2)).unwrap();
        let p = y_vs_z.category_probs;
        let expected = (0.8f64 / 0.2).ln() / 4.0;
        assert!(((p[0] / p[1]).ln() - expected).abs() < 1e-9);
    }

    #[test]
    fn test_load_multiple_judges() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m1","judge_endpoint":"http://e1","logprobs":false}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.4,0.6],"judge_model":"m2","judge_endpoint":"http://e2","logprobs":false}"#,
        ]);
        let (edges, _, _, judges, display_names, _, _, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(edges.len(), 2);
        assert_eq!(judges.len(), 2);
        assert_ne!(judges[0], judges[1]);
        assert!(display_names[0].contains("m1"));
        assert!(display_names[1].contains("m2"));
    }

    #[test]
    fn test_verdict_temperature_applied() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, _, _, _, _, _, _, _, _, _) = load_edges(f.path(), Some(3.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert!(edges[0].category_probs[0] < 0.9);
        assert!(edges[0].category_probs[0] > 0.5);
    }

    #[test]
    fn test_empty_lines_skipped() {
        let f = write_jsonl(&[
            "",
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
            "",
        ]);
        let (edges, _, _, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(total, 1);
    }

    #[test]
    fn test_text_hashes_used_for_identity() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"Long title trun...","item2":"B","item1_text_hash":"00000000000000ab","item2_text_hash":"00000000000000cd","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
            r#"{"refit":0,"item1":"Long title trun...","item2":"B","item1_text_hash":"00000000000000ef","item2_text_hash":"00000000000000cd","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 2);
        assert_eq!(names.len(), 3);
        assert_eq!(edges[0].item1, 0);
        assert_eq!(edges[1].item1, 2);
    }

    #[test]
    fn test_lineup_size_out_of_range_skipped() {
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["X"],"ranking":[0],"place_probs":[],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["A", "B"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_two_item_lineup_record_rejected_with_line_number() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
            r#"{"refit":0,"items":["A","B"],"item_text_hashes":["34482beefb0cc992","b0e6004ac03e61d2"],"ranking":[0,1],"place_probs":[1.0],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
        ]);
        for expected in [None, Some(2)] {
            let err = load_edges(f.path(), Some(1.0), &HashMap::new(), expected, false, &SilentReporter)
                .expect_err("2-item lineup record must fail");
            assert!(matches!(err, Error::Input(_)), "{err:?}");
            let msg = err.to_string();
            assert!(msg.contains(":2:") && msg.contains("pairwise format"), "{msg}");
        }

        let only_two = write_jsonl(&[
            r#"{"refit":0,"items":["A","B"],"item_text_hashes":["34482beefb0cc992","b0e6004ac03e61d2"],"ranking":[0,1],"place_probs":[1.0],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
        ]);
        let err = load_edges(only_two.path(), Some(1.0), &HashMap::new(), Some(3), false, &SilentReporter)
            .expect_err("2-item lineup record must fail for lineup size 3");
        assert!(matches!(err, Error::Input(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains(":1:") && msg.contains("lineup size 3"), "{msg}");
    }

    #[test]
    fn test_invalid_category_probs_skipped() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.0,0.0],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[1.5,0.5],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.2,0.2],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"C","item2":"D","item1_text_hash":"9188835ed6d49e09","item2_text_hash":"3cec0b494074c4b1","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["D", "C"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_invalid_lineup_verdict_skipped() {
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["X","Y","Z"],"ranking":[0,0,2],"place_probs":[0.9,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"items":["X","Y","Z"],"ranking":[0,1,3],"place_probs":[0.9,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"items":["X","Y","Z"],"ranking":[0,1,2],"place_probs":[1.5,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"items":["X","Y","Z"],"ranking":[0,1,2],"place_probs":[0.9,-0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["A", "B"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_missing_logprobs_skipped() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e"}"#,
            r#"{"refit":0,"item1":"C","item2":"D","item1_text_hash":"9188835ed6d49e09","item2_text_hash":"3cec0b494074c4b1","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["D", "C"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_skipped_record_leaves_no_phantom_items() {
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["Ghost1","Ghost2","Ghost3"],"ranking":[0,1,2],"place_probs":[0.5],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["A", "B"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_skipped_record_leaves_no_phantom_judges() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","category_probs":[0.0,0.0],"judge_model":"phantom","judge_endpoint":"http://phantom","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"real","judge_endpoint":"http://real","logprobs":true}"#,
        ]);
        let (_, _, _, judges, display_names, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(judges.len(), 1);
        assert!(display_names[0].contains("real"));
    }

    #[test]
    fn test_duplicate_lineup_items_skipped() {
        let f = write_jsonl(&[
            r#"{"refit":0,"items":["Same","Same","Other"],"item_text_hashes":["4b40ab569b4eb741","4b40ab569b4eb741","2d12788030f6dda9"],"ranking":[0,1,2],"place_probs":[0.5,0.6],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["A", "B"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_pairwise_self_edge_skipped() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"A","item1_text_hash":"34482beefb0cc992","item2_text_hash":"34482beefb0cc992","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"C","item2":"D","item1_text_hash":"9188835ed6d49e09","item2_text_hash":"3cec0b494074c4b1","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
        ]);
        let (edges, _, names, _, _, _, total, _, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total, 1);
        assert_eq!(names, vec!["D", "C"]);
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn test_logprobs_mode_not_set_by_skipped_records() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","category_probs":[0.0,0.0],"judge_model":"m","judge_endpoint":"http://e","logprobs":true}"#,
            r#"{"refit":0,"item1":"C","item2":"D","item1_text_hash":"9188835ed6d49e09","item2_text_hash":"3cec0b494074c4b1","category_probs":[0.6,0.4],"judge_model":"m","judge_endpoint":"http://e","logprobs":false}"#,
        ]);
        let (_, _, _, _, _, _, _, logprobs, _, _, _) = load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert!(!logprobs);
    }

    #[test]
    fn test_mixed_logprobs_modes_rejected() {
        let mut seen = None;
        let p = Path::new("mixed.jsonl");
        assert!(check_logprobs_consistency(&mut seen, true, p, 1).is_ok());
        assert!(check_logprobs_consistency(&mut seen, true, p, 2).is_ok());
        let err = check_logprobs_consistency(&mut seen, false, p, 3).unwrap_err();
        assert!(matches!(err, Error::Input(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("mixed logprobs modes"), "unexpected error: {msg}");
        assert!(msg.contains("line 1"), "should name the first line: {msg}");
    }

    #[test]
    fn test_temper_verdict_identity() {
        let result = temper_verdict([0.7, 0.3], 1.0);
        assert!((result[0] - 0.7).abs() < 1e-9);
        assert!((result[1] - 0.3).abs() < 1e-9);
    }

    #[test]
    fn test_temper_verdict_softens() {
        let result = temper_verdict([0.9, 0.1], 3.0);
        assert!(result[0] < 0.9);
        assert!(result[0] > 0.5);
        assert!((result[0] + result[1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_auto_verdict_temperature_deliberation_true() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":true}"#,
        ]);
        let (edges, _, _, _, _, _, _, _, temps, _, _) = load_edges(f.path(), None, &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert!(temps.values().all(|&t| t == 3.0));
        assert!(edges[0].category_probs[0] < 0.9);
    }

    #[test]
    fn test_auto_verdict_temperature_deliberation_false() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
        ]);
        let (edges, _, _, _, _, _, _, _, temps, _, _) = load_edges(f.path(), None, &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert!(temps.values().all(|&t| t == 1.0));
        assert!((edges[0].category_probs[0] - 0.9).abs() < 1e-9);
    }

    #[test]
    fn test_per_judge_verdict_temperature() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m1","judge_endpoint":"http://e1","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m2","judge_endpoint":"http://e2","logprobs":true}"#,
        ]);
        let mut per_judge = HashMap::new();
        per_judge.insert("m1@http://e1".to_string(), 1.0);
        per_judge.insert("m2@http://e2".to_string(), 3.0);
        let (edges, _, _, judges, _, _, _, _, temps, _, _) = load_edges(f.path(), None, &per_judge, None, false, &SilentReporter).unwrap();
        assert_eq!(judges.len(), 2);
        let j1 = judge_hash("http://e1", "m1");
        let j2 = judge_hash("http://e2", "m2");
        assert_eq!(temps[&j1], 1.0);
        assert_eq!(temps[&j2], 3.0);
        let e1 = edges.iter().find(|e| e.judge_id == j1).unwrap();
        let e2 = edges.iter().find(|e| e.judge_id == j2).unwrap();
        assert!((e1.category_probs[0] - 0.9).abs() < 1e-9);
        assert!(e2.category_probs[0] < 0.9);
    }

    #[test]
    fn test_per_judge_overrides_global() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m1","judge_endpoint":"http://e1","logprobs":true}"#,
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m2","judge_endpoint":"http://e2","logprobs":true}"#,
        ]);
        let mut per_judge = HashMap::new();
        per_judge.insert("m1@http://e1".to_string(), 1.0);
        let (_, _, _, _, _, _, _, _, temps, _, _) = load_edges(f.path(), Some(3.0), &per_judge, None, false, &SilentReporter).unwrap();
        let j1 = judge_hash("http://e1", "m1");
        let j2 = judge_hash("http://e2", "m2");
        assert_eq!(temps[&j1], 1.0);
        assert_eq!(temps[&j2], 3.0);
    }

    #[test]
    fn test_score_run_returns_ranking_output() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
            r#"{"refit":0,"item1":"B","item2":"C","item1_text_hash":"b0e6004ac03e61d2","item2_text_hash":"9188835ed6d49e09","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
        ]);
        let cli = <crate::args::Cli as clap::Parser>::parse_from([
            "nanojudge",
            "score",
            f.path().to_str().unwrap(),
        ]);
        let crate::args::Commands::Score(score_args) = cli.command else {
            unreachable!();
        };

        let out = run(score_args, &SilentReporter).unwrap();
        assert_eq!(out.total_judgements, 2);
        assert_eq!(out.loaded_judgements, None);
        assert_eq!(out.scoring.rankings.len(), 3);
        let ordered_names: Vec<&str> = out
            .scoring
            .rankings
            .iter()
            .map(|r| out.item_names[r.item as usize].as_str())
            .collect();
        assert_eq!(ordered_names, vec!["A", "B", "C"]);
    }

    #[test]
    fn test_score_run_reader_scores_in_memory_jsonl() {
        let jsonl = concat!(
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
            "\n",
            r#"{"refit":0,"item1":"B","item2":"C","item1_text_hash":"b0e6004ac03e61d2","item2_text_hash":"9188835ed6d49e09","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
            "\n",
        );
        let out = run_reader(jsonl.as_bytes(), ScoreOptions::default(), &SilentReporter).unwrap();
        let ordered_names: Vec<&str> = out
            .scoring
            .rankings
            .iter()
            .map(|r| out.item_names[r.item as usize].as_str())
            .collect();
        assert_eq!(ordered_names, vec!["A", "B", "C"]);
    }

    #[test]
    fn test_load_edges_keep_records_flag_and_prompt_stripping() {
        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.7,0.3],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"prompt":"huge prompt text","response":"Verdict: Option 1","reasoning":"thought"}"#,
            r#"{"refit":0,"items":["A","B","C"],"item_text_hashes":["34482beefb0cc992","b0e6004ac03e61d2","9188835ed6d49e09"],"ranking":[0,1,2],"place_probs":[0.9,0.8],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"prompt":"huge lineup prompt","response":"First place is Option A"}"#,
        ]);

        // keep_records = false (score path) drops all JSON records while loading every edge.
        let (edges_no_rec, _, _, _, _, _, total_no_rec, _, _, _, records_empty) =
            load_edges(f.path(), Some(1.0), &HashMap::new(), None, false, &SilentReporter).unwrap();
        assert_eq!(total_no_rec, 2);
        assert_eq!(edges_no_rec.len(), 4);
        assert!(records_empty.is_empty());

        // keep_records = true (rank reuse path) keeps records with "prompt" stripped and other fields intact.
        let (edges_with_rec, _, _, _, _, _, total_with_rec, _, _, _, records) =
            load_edges(f.path(), Some(1.0), &HashMap::new(), None, true, &SilentReporter).unwrap();
        assert_eq!(total_with_rec, 2);
        assert_eq!(edges_with_rec.len(), 4);
        assert_eq!(records.len(), 2);
        assert!(records[0].get("prompt").is_none());
        assert_eq!(records[0]["response"], "Verdict: Option 1");
        assert_eq!(records[0]["reasoning"], "thought");
        assert!(records[1].get("prompt").is_none());
        assert_eq!(records[1]["response"], "First place is Option A");
    }

    #[test]
    fn test_score_run_file_waits_for_exclusive_jsonl_lock() {
        use std::io::Write;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let f = write_jsonl(&[
            r#"{"refit":0,"item1":"A","item2":"B","item1_text_hash":"34482beefb0cc992","item2_text_hash":"b0e6004ac03e61d2","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
            r#"{"refit":0,"item1":"B","item2":"C","item1_text_hash":"b0e6004ac03e61d2","item2_text_hash":"9188835ed6d49e09","category_probs":[0.9,0.1],"judge_model":"m","judge_endpoint":"http://e","logprobs":true,"deliberation":false}"#,
        ]);
        let path = f.path().to_path_buf();

        // Simulate an active JsonlWriter holding the exclusive lock mid-write
        // with a partial line that will be rolled back before unlocking.
        let mut writer_file = std::fs::OpenOptions::new()
            .read(true)
            .append(true)
            .open(&path)
            .unwrap();
        writer_file.lock().unwrap();
        let len_before = writer_file.metadata().unwrap().len();
        writer_file.write_all(b"{\"refit\":1,\"item1\":\"A\"").unwrap();

        let started = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let started_t = started.clone();
        let finished_t = finished.clone();
        let path_t = path.clone();
        let handle = std::thread::spawn(move || {
            started_t.store(true, Ordering::Release);
            let out = run_file(&path_t, ScoreOptions::default(), &SilentReporter).unwrap();
            finished_t.store(true, Ordering::Release);
            out
        });

        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !finished.load(Ordering::Acquire),
            "score::run_file must wait for exclusive writer lock instead of reading a partial line"
        );

        writer_file.set_len(len_before).unwrap();
        writer_file.unlock().unwrap();

        let out = handle.join().unwrap();
        let ordered_names: Vec<&str> = out
            .scoring
            .rankings
            .iter()
            .map(|r| out.item_names[r.item as usize].as_str())
            .collect();
        assert_eq!(ordered_names, vec!["A", "B", "C"]);
    }
}
