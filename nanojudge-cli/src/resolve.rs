use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use nanojudge_core::constants::{MAX_LINEUP_SIZE, MIN_LINEUP_SIZE};
use nanojudge_core::{JudgementDistribution, judge_hash};

use crate::args::{ConfigArgs, OutputFormat};
use crate::config;
use crate::Error;
use crate::parse;
use crate::prompt;
use crate::report::Reporter;
use crate::{
    DEFAULT_BIAS_PRIOR, DEFAULT_BIAS_PRIOR_TAU2, DEFAULT_CONFIDENCE_LEVEL, DEFAULT_PRIOR_TAU2,
    DEFAULT_REGULARIZATION_STRENGTH,
};

const DEFAULT_CONCURRENCY: usize = 16;
const DEFAULT_TEMPERATURE_JITTER: f64 = 0.0;
const DEFAULT_MAX_RETRIES: usize = 3;
const DEFAULT_DELIBERATION_LENGTH: &str = "2 paragraphs";

/// Default `max_tokens` for pairwise judgements with deliberation disabled:
/// just the verdict. The endpoint probe also uses it for its short requests.
pub const NO_DELIBERATION_MAX_TOKENS: u32 = 16;

/// Default output tokens per ranking line for lineups with deliberation
/// disabled. A line reads "First place is Option A" — about 7 tokens; 16
/// leaves room for tokenizer variation across models.
const TOKENS_PER_RANKING_LINE: u32 = 16;
const DEFAULT_SELECTION_DRAWS: usize = 1000;
// A verdict token written after deliberation is near-deterministic, so
// its logprobs read overconfident and get decompressed by default. Without
// deliberation, the verdict token is the model's first expression of preference
// and its logprobs are left untouched.
pub(crate) const DEFAULT_VERDICT_TEMPERATURE_DELIBERATION: f64 = 3.0;
pub(crate) const DEFAULT_VERDICT_TEMPERATURE_NO_DELIBERATION: f64 = 1.0;

/// Merge a CLI value with a config file value. CLI wins.
/// Warns via `reporter` if both are set and differ.
fn merge_opt<T: PartialEq + std::fmt::Display>(
    cli: Option<T>,
    cfg: Option<T>,
    flag: &str,
    reporter: &dyn Reporter,
) -> Option<T> {
    match (cli, cfg) {
        (Some(c), Some(f)) => {
            if c != f {
                reporter.line(&format!("Warning: --{flag} ({c}) overrides config file value ({f})"));
            }
            Some(c)
        }
        (c @ Some(_), None) => c,
        (None, f) => f,
    }
}

/// Resolved configuration — CLI args merged with config file values.
/// All required values are concrete (no Options except genuinely optional ones).
pub struct ResolvedConfig {
    pub judgement_distribution: JudgementDistribution,
    /// Number of items in each judged lineup: 2 (default) up to 9.
    pub lineup_size: usize,
    /// Top-heavy selection sharpness (power applied to each item's uncertainty
    /// ratio around the top-k boundary). Finite and > 0.
    pub selection_sharpness: f64,
    /// How many top places top-heavy selection aims to settle (1 = first
    /// place). >= 1; the upper bound (the item count) is enforced at rank time
    /// once the item count is known.
    pub selection_top_k: usize,
    /// Random draws per refit for estimating each item's chance of being in
    /// the top k. >= 1.
    pub selection_draws: usize,
    /// Top-heavy selection cutoff (minimum uncertainty ratio to stay a
    /// candidate). In [0, 1); 0 disables the cutoff.
    pub selection_cutoff: f64,
    /// Top-heavy proportional-fair coverage pull. Finite and >= 0; 0 disables it.
    pub selection_coverage: f64,
    /// Early-stop confidence for top-heavy runs: end the run once the
    /// probability that every item is on its likelier side of the top-k
    /// boundary (the product of the per-item side probabilities) reaches this
    /// value. In
    /// (0.5, 1.0) when set. `None` = no early stop (the run always uses its
    /// full budget) — there is deliberately no default.
    pub stop_confidence: Option<f64>,
    pub retries: usize,
    pub deliberation_length: String,
    pub deliberation_enabled: bool,
    pub prompt_template: String,
    pub confidence_level: f64,
    pub regularization_strength: f64,
    pub bias_prior_logit: f64,
    pub matchmaking_sharpness: f64,
    pub min_uniform_edges: usize,
    pub judgements_per_refit: Option<usize>,
    pub prior_tau2: f64,
    pub bias_prior_tau2: f64,
    pub live_top: Option<usize>,
    pub emit_interim_rankings: bool,
    pub save_successful_judgements: Option<PathBuf>,
    pub save_prompt_text: bool,
    pub save_response_text: bool,
    pub save_reasoning_text: bool,
    pub output_format: OutputFormat,
    pub verbose: bool,
    pub save_failed_judgements: Option<PathBuf>,
    pub seed: Option<u64>,
}

/// A resolved judge — all fields concrete, ready to build LlmConfig.
pub struct ResolvedJudge {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub temperature: f64,
    pub temperature_jitter: f64,
    pub presence_penalty: Option<f64>,
    pub top_p: Option<f64>,
    pub logprobs: bool,
    pub concurrency: usize,
    pub weight: f64,
    pub min_logprob_coverage: f64,
    /// Temperature applied to this judge's parsed verdict distributions
    /// (q^(1/T)) before edges are built. Finite and > 0; 1.0 = identity.
    pub verdict_temperature: f64,
    pub max_tokens: u32,
    pub reasoning_effort: Option<String>,
    pub chat_template_kwargs: Option<HashMap<String, serde_json::Value>>,
    pub provider: Option<HashMap<String, serde_json::Value>>,
    /// None waits indefinitely (see `JudgeConfig::request_timeout_secs`).
    pub request_timeout: Option<Duration>,
    pub judge_id: u64,
    pub display_name: String,
}

fn toml_to_json(v: &toml::Value) -> serde_json::Value {
    match v {
        toml::Value::String(s) => serde_json::Value::String(s.clone()),
        toml::Value::Integer(i) => serde_json::json!(i),
        toml::Value::Float(f) => serde_json::json!(f),
        toml::Value::Boolean(b) => serde_json::Value::Bool(*b),
        toml::Value::Array(a) => serde_json::Value::Array(a.iter().map(toml_to_json).collect()),
        toml::Value::Table(t) => {
            let m = t.iter().map(|(k, v)| (k.clone(), toml_to_json(v))).collect();
            serde_json::Value::Object(m)
        }
        toml::Value::Datetime(d) => serde_json::Value::String(d.to_string()),
    }
}

/// Resolve judges from [[judge]] blocks in the config.
/// Errors if no judges are defined.
pub fn resolve_judges(
    shared: &ConfigArgs,
    cfg: &config::NanojudgeConfig,
    config_path: Option<&Path>,
    deliberation_enabled: bool,
    lineup_size: usize,
    reporter: &dyn Reporter,
) -> crate::Result<Vec<ResolvedJudge>> {
    let judge_configs = cfg.judge.as_ref().filter(|j| !j.is_empty()).ok_or_else(|| {
        let where_desc = match config_path {
            Some(p) => format!("in {}", p.display()),
            None => "in config".to_string(),
        };
        Error::Config(format!(
            "No [[judge]] blocks defined {where_desc}. At least one judge is required.\n\
             Example:\n\n  [[judge]]\n  endpoint = \"http://localhost:8000\"\n  model = \"my-model\"\n  temperature = 0.7",
        ))
    })?;

    // Validate: non-empty endpoint and model, no duplicate endpoint+model
    let mut seen = HashSet::new();
    for jc in judge_configs {
        if jc.endpoint.trim().is_empty() {
            return Err(Error::Config("Judge endpoint cannot be empty.".into()));
        }
        if jc.model.trim().is_empty() {
            return Err(Error::Config(format!(
                "Judge at {} has an empty model. Set model in the judge config.",
                jc.endpoint
            )));
        }
        let key = format!("{}\0{}", jc.endpoint, jc.model);
        if !seen.insert(key) {
            return Err(Error::Config(format!(
                "Duplicate judge: endpoint=\"{}\" model=\"{}\". Each judge must have a unique endpoint+model combination.",
                jc.endpoint, jc.model
            )));
        }
    }

    let global_logprobs = merge_opt(shared.logprobs, cfg.logprobs, "logprobs", reporter)
        .unwrap_or(false);

    let global_concurrency = merge_opt(shared.concurrency, cfg.concurrency, "concurrency", reporter)
        .unwrap_or(DEFAULT_CONCURRENCY);
    if global_concurrency == 0 {
        return Err(Error::Config("concurrency must be at least 1".into()));
    }

    let global_min_logprob_coverage = merge_opt(shared.min_logprob_coverage, cfg.min_logprob_coverage, "min-logprob-coverage", reporter)
        .unwrap_or(parse::DEFAULT_MIN_LOGPROB_COVERAGE);
    if !global_min_logprob_coverage.is_finite() || global_min_logprob_coverage <= 0.0 || global_min_logprob_coverage > 1.0 {
        return Err(Error::Config(format!(
            "min_logprob_coverage={global_min_logprob_coverage}, must be finite, > 0.0 and <= 1.0"
        )));
    }

    let global_verdict_temperature = merge_opt(shared.verdict_temperature, cfg.verdict_temperature, "verdict-temperature", reporter)
        .unwrap_or(if deliberation_enabled {
            DEFAULT_VERDICT_TEMPERATURE_DELIBERATION
        } else {
            DEFAULT_VERDICT_TEMPERATURE_NO_DELIBERATION
        });
    if !global_verdict_temperature.is_finite() || global_verdict_temperature <= 0.0 {
        return Err(Error::Config(format!(
            "verdict_temperature={global_verdict_temperature}, must be finite and > 0"
        )));
    }

    // CLI --api-key or OPENAI_API_KEY env var
    let cli_api_key = shared.api_key.clone()
        .or_else(|| std::env::var("OPENAI_API_KEY").ok());

    // Resolve max_tokens: per-judge → mode default. With deliberation off the
    // default fits just the verdict (one ranking line per item for lineups);
    // with it on, the average of specified judges, else 2048.
    let specified_max_tokens: Vec<u32> = judge_configs.iter()
        .filter_map(|jc| jc.max_tokens)
        .collect();
    let default_max_tokens = if !deliberation_enabled {
        if lineup_size >= 3 {
            TOKENS_PER_RANKING_LINE * lineup_size as u32
        } else {
            NO_DELIBERATION_MAX_TOKENS
        }
    } else if specified_max_tokens.is_empty() {
        2048
    } else {
        let sum: u64 = specified_max_tokens.iter().map(|&n| u64::from(n)).sum();
        (sum / specified_max_tokens.len() as u64) as u32
    };

    // Compute display names: model is default, disambiguate with the endpoint if models collide
    let mut model_counts: HashMap<String, usize> = HashMap::new();
    for jc in judge_configs {
        *model_counts.entry(jc.model.clone()).or_insert(0) += 1;
    }

    let mut judges: Vec<ResolvedJudge> = Vec::with_capacity(judge_configs.len());

    for jc in judge_configs {
        let temperature = jc.temperature.ok_or_else(|| {
            Error::Config(format!(
                "No temperature specified for judge {}. Set temperature in the [[judge]] block.",
                jc.model,
            ))
        })?;

        // Reasoning length varies too much between models for any default to fit.
        if jc.reasoning_effort.as_deref() != Some("none") && jc.max_tokens.is_none() {
            return Err(Error::Config(format!(
                "No max_tokens specified for judge {}. Set max_tokens in the [[judge]] block \
                 (required unless reasoning_effort = \"none\").",
                jc.model,
            )));
        }

        let temperature_jitter = jc.temperature_jitter.unwrap_or(DEFAULT_TEMPERATURE_JITTER);
        let max_tokens = jc.max_tokens.unwrap_or(default_max_tokens);
        validate_judge_sampling_params(
            &jc.model,
            temperature,
            temperature_jitter,
            jc.top_p,
            jc.presence_penalty,
            max_tokens,
        )
        .map_err(Error::Config)?;

        let api_key = if let Some(ref key) = jc.api_key {
            Some(key.clone())
        } else if let Some(ref env_name) = jc.api_key_env {
            match std::env::var(env_name) {
                Ok(key) => Some(key),
                Err(_) => {
                    return Err(Error::Config(format!(
                        "Judge {}: api_key_env = \"{}\" but that environment variable is not set.",
                        jc.model, env_name
                    )));
                }
            }
        } else {
            cli_api_key.clone()
        };

        let display_name = if model_counts[&jc.model] > 1 {
            // endpoint+model is unique (validated above), so the full endpoint
            // always disambiguates. The host alone does not when two judges
            // share a host and differ only by path.
            let endpoint = jc.endpoint
                .trim_start_matches("http://")
                .trim_start_matches("https://");
            format!("{} ({})", jc.model, endpoint)
        } else {
            jc.model.clone()
        };

        let endpoint_url = reqwest::Url::parse(&jc.endpoint).map_err(|e| {
            Error::Config(format!("Judge {}: invalid endpoint \"{}\": {}", jc.model, jc.endpoint, e))
        })?;
        if !matches!(endpoint_url.scheme(), "http" | "https") {
            return Err(Error::Config(format!(
                "Judge {}: invalid endpoint \"{}\": expected an http:// or https:// URL",
                jc.model, jc.endpoint
            )));
        }
        // OpenRouter can serve each request from a different provider, so an
        // unpinned judge's probe may describe a provider its run never uses.
        if endpoint_url.host_str() == Some("openrouter.ai") && jc.provider.is_none() {
            return Err(Error::Config(format!(
                "Judge {}: OpenRouter judges must pin a provider with `provider`, e.g. \
                 provider = {{ only = [\"xiaomi\"], allow_fallbacks = false }}",
                jc.model
            )));
        }

        let judge_id = judge_hash(&jc.endpoint, &jc.model);
        let weight = jc.weight.unwrap_or(1.0);
        if !weight.is_finite() || weight < 0.0 {
            return Err(Error::Config(format!(
                "Judge {} has invalid weight {}. Weights must be finite and >= 0.",
                jc.model, weight
            )));
        }

        let min_logprob_coverage = jc.min_logprob_coverage.unwrap_or(global_min_logprob_coverage);
        if !min_logprob_coverage.is_finite() || min_logprob_coverage <= 0.0 || min_logprob_coverage > 1.0 {
            return Err(Error::Config(format!(
                "Judge {} has min_logprob_coverage={}, must be finite, > 0.0 and <= 1.0",
                jc.model, min_logprob_coverage
            )));
        }

        let verdict_temperature = jc.verdict_temperature.unwrap_or(global_verdict_temperature);
        if !verdict_temperature.is_finite() || verdict_temperature <= 0.0 {
            return Err(Error::Config(format!(
                "Judge {} has verdict_temperature={}, must be finite and > 0",
                jc.model, verdict_temperature
            )));
        }

        let request_timeout = match jc.request_timeout_secs {
            Some(secs) => match Duration::try_from_secs_f64(secs) {
                Ok(timeout) if !timeout.is_zero() => Some(timeout),
                _ => {
                    return Err(Error::Config(format!(
                        "Judge {} has request_timeout_secs={}, must be finite and > 0",
                        jc.model, secs
                    )));
                }
            },
            None => None,
        };

        let concurrency = jc.concurrency.unwrap_or(global_concurrency);
        if concurrency == 0 {
            return Err(Error::Config(format!(
                "judge '{}': concurrency must be at least 1",
                jc.endpoint
            )));
        }

        judges.push(ResolvedJudge {
            endpoint: jc.endpoint.clone(),
            model: jc.model.clone(),
            api_key,
            temperature,
            temperature_jitter,
            presence_penalty: jc.presence_penalty,
            top_p: jc.top_p,
            logprobs: global_logprobs,
            concurrency,
            weight,
            min_logprob_coverage,
            verdict_temperature,
            max_tokens,
            reasoning_effort: jc.reasoning_effort.clone(),
            chat_template_kwargs: jc.chat_template_kwargs.as_ref().map(|m| {
                m.iter().map(|(k, v)| (k.clone(), toml_to_json(v))).collect()
            }),
            provider: jc.provider.as_ref().map(|m| {
                m.iter().map(|(k, v)| (k.clone(), toml_to_json(v))).collect()
            }),
            request_timeout,
            judge_id,
            display_name,
        });
    }

    if !judges.iter().any(|j| j.weight > 0.0) {
        return Err(Error::Config("At least one judge must have positive weight.".into()));
    }

    // Print message only after all judges pass validation so a judge that
    // requires explicit max_tokens doesn't get a misleading fallback notice.
    if deliberation_enabled && !specified_max_tokens.is_empty() && specified_max_tokens.len() < judge_configs.len() {
        let missing: Vec<&str> = judge_configs.iter()
            .filter(|jc| jc.max_tokens.is_none())
            .map(|jc| jc.model.as_str())
            .collect();
        let specified: Vec<String> = judge_configs.iter()
            .filter_map(|jc| jc.max_tokens.map(|_| jc.model.clone()))
            .collect();
        reporter.line(&format!(
            "max_tokens not set for {}; using {} (average of {})",
            missing.join(", "), default_max_tokens, specified.join(", ")
        ));
    }

    // Temperature jitter diversifies analyses; without deliberation or
    // reasoning there is no analysis to diversify, so disable it and warn.
    if !deliberation_enabled {
        for judge in &mut judges {
            if judge.reasoning_effort.as_deref() == Some("none") && judge.temperature_jitter > 0.0 {
                reporter.line(&format!(
                    "Warning: {}: temperature_jitter is ignored when both deliberation and reasoning are disabled",
                    judge.display_name,
                ));
                judge.temperature_jitter = 0.0;
            }
        }
    }

    Ok(judges)
}

fn validate_judge_sampling_params(
    model: &str,
    temperature: f64,
    temperature_jitter: f64,
    top_p: Option<f64>,
    presence_penalty: Option<f64>,
    max_tokens: u32,
) -> Result<(), String> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(format!(
            "Judge {model} has temperature={temperature}, must be finite and >= 0"
        ));
    }
    if !temperature_jitter.is_finite() || temperature_jitter < 0.0 {
        return Err(format!(
            "Judge {model} has temperature_jitter={temperature_jitter}, must be finite and >= 0"
        ));
    }
    if let Some(p) = top_p
        && (!p.is_finite() || p <= 0.0 || p > 1.0)
    {
        return Err(format!(
            "Judge {model} has top_p={p}, must be finite, > 0.0 and <= 1.0"
        ));
    }
    if let Some(p) = presence_penalty
        && !p.is_finite()
    {
        return Err(format!(
            "Judge {model} has presence_penalty={p}, must be finite"
        ));
    }
    if max_tokens == 0 {
        return Err(format!(
            "Judge {model} has max_tokens=0, must be at least 1"
        ));
    }
    Ok(())
}

/// Resolve the ranking budget. Kept out of resolve_config() because only
/// `rank` uses it; `probe` and `benchmark` shouldn't have to set it.
pub fn resolve_judgements_per_item(
    shared: &ConfigArgs,
    cfg: &config::NanojudgeConfig,
    reporter: &dyn Reporter,
) -> crate::Result<usize> {
    let judgements_per_item = merge_opt(shared.judgements_per_item, cfg.judgements_per_item, "judgements-per-item", reporter)
        .ok_or_else(|| Error::Config("judgements-per-item is required (set it on the CLI or in the config)".into()))?;
    if judgements_per_item == 0 {
        return Err(Error::Config("judgements-per-item must be at least 1".into()));
    }
    Ok(judgements_per_item)
}

/// Resolve CLI args + config file + defaults into final config.
/// Judge-specific settings (endpoint, model, temperature, etc.) are handled by resolve_judges().
pub fn resolve_config(
    shared: &ConfigArgs,
    cfg: &config::NanojudgeConfig,
    reporter: &dyn Reporter,
) -> crate::Result<ResolvedConfig> {
    resolve_config_with_template(shared, cfg, None, reporter)
}

/// Same as [`resolve_config`], but accepts an optional in-memory prompt template
/// string that overrides any `prompt_template` file path without touching disk.
pub fn resolve_config_with_template(
    shared: &ConfigArgs,
    cfg: &config::NanojudgeConfig,
    inline_template: Option<&str>,
    reporter: &dyn Reporter,
) -> crate::Result<ResolvedConfig> {
    let judgement_distribution_str = merge_opt(shared.judgement_distribution.clone(), cfg.judgement_distribution.clone(), "judgement-distribution", reporter)
        .unwrap_or_else(|| "top-heavy".to_string());
    let judgement_distribution = match judgement_distribution_str.as_str() {
        "uniform" => JudgementDistribution::Uniform,
        "top-heavy" => JudgementDistribution::TopHeavy,
        other => return Err(Error::Config(format!("Unknown judgement distribution \"{other}\". Use \"uniform\" or \"top-heavy\"."))),
    };

    let lineup_size = merge_opt(shared.lineup_size, cfg.lineup_size, "lineup-size", reporter)
        .unwrap_or(2);
    if !(MIN_LINEUP_SIZE..=MAX_LINEUP_SIZE).contains(&lineup_size) {
        return Err(Error::Config(format!(
            "lineup-size={lineup_size}, must be between {MIN_LINEUP_SIZE} and {MAX_LINEUP_SIZE}"
        )));
    }
    // Size 2 keeps the dedicated pairwise path (graded clear/narrow verdicts);
    // 3 and up run the lineup path.
    let uses_lineups = lineup_size >= 3;

    // Top-heavy selection tuning (only used with the top-heavy distribution).
    let selection_sharpness = merge_opt(shared.selection_sharpness, cfg.selection_sharpness, "selection-sharpness", reporter)
        .unwrap_or(0.7);
    if !selection_sharpness.is_finite() || selection_sharpness <= 0.0 {
        return Err(Error::Config(format!("selection-sharpness={selection_sharpness}, must be finite and > 0")));
    }
    let selection_top_k = merge_opt(shared.selection_top_k, cfg.selection_top_k, "selection-top-k", reporter)
        .unwrap_or(1);
    if selection_top_k < 1 {
        return Err(Error::Config(format!("selection-top-k={selection_top_k}, must be >= 1 (1 aims at first place)")));
    }
    let selection_draws = merge_opt(shared.selection_draws, cfg.selection_draws, "selection-draws", reporter)
        .unwrap_or(DEFAULT_SELECTION_DRAWS);
    if selection_draws < 1 {
        return Err(Error::Config(format!("selection-draws={selection_draws}, must be >= 1")));
    }
    let selection_cutoff = merge_opt(shared.cutoff, cfg.cutoff, "cutoff", reporter)
        .unwrap_or(0.0);
    if !selection_cutoff.is_finite() || !(0.0..1.0).contains(&selection_cutoff) {
        return Err(Error::Config(format!("cutoff={selection_cutoff}, must be in [0.0, 1.0) — 0 disables the cutoff")));
    }
    let selection_coverage = merge_opt(shared.coverage, cfg.coverage, "coverage", reporter)
        .unwrap_or(1.0);
    if !selection_coverage.is_finite() || selection_coverage < 0.0 {
        return Err(Error::Config(format!("coverage={selection_coverage}, must be finite and >= 0 (0 disables it)")));
    }
    // Early stop has deliberately no default: absent means the run always uses
    // its full budget.
    let stop_confidence = merge_opt(shared.stop_confidence, cfg.stop_confidence, "stop-confidence", reporter);
    if let Some(c) = stop_confidence {
        if !c.is_finite() || c <= 0.5 || c >= 1.0 {
            return Err(Error::Config(format!("stop-confidence={c}, must be in (0.5, 1.0), e.g. 0.95")));
        }
        if matches!(judgement_distribution, JudgementDistribution::Uniform) {
            return Err(Error::Config(
                "stop-confidence requires judgement-distribution = \"top-heavy\" (uniform runs have no top-k boundary to measure against)".into(),
            ));
        }
    }
    let retries = merge_opt(shared.retries, cfg.retries, "retries", reporter)
        .unwrap_or(DEFAULT_MAX_RETRIES);
    let deliberation_length = merge_opt(shared.deliberation_length.clone(), cfg.deliberation_length.clone(), "deliberation-length", reporter)
        .unwrap_or_else(|| DEFAULT_DELIBERATION_LENGTH.to_string());

    let confidence_level = merge_opt(shared.confidence_level, cfg.confidence_level, "confidence-level", reporter)
        .unwrap_or(DEFAULT_CONFIDENCE_LEVEL);
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(Error::Config(format!(
            "confidence-level={confidence_level}, must be between 0.0 and 1.0 (exclusive)"
        )));
    }
    let regularization_strength = merge_opt(shared.regularization_strength, cfg.regularization_strength, "regularization-strength", reporter)
        .unwrap_or(DEFAULT_REGULARIZATION_STRENGTH);
    if !regularization_strength.is_finite() || regularization_strength <= 0.0 {
        return Err(Error::Config(format!("regularization-strength={regularization_strength}, must be finite and > 0")));
    }
    let matchmaking_sharpness = merge_opt(shared.matchmaking_sharpness, cfg.matchmaking_sharpness, "matchmaking-sharpness", reporter)
        .unwrap_or(1.0);
    if !matchmaking_sharpness.is_finite() || matchmaking_sharpness <= 0.0 {
        return Err(Error::Config(format!("matchmaking-sharpness={matchmaking_sharpness}, must be finite and > 0")));
    }
    let min_uniform_edges = merge_opt(shared.min_uniform_edges, cfg.min_uniform_edges, "min-uniform-edges", reporter)
        .unwrap_or(2);
    if min_uniform_edges == 0 {
        // 0 would let top-heavy pairing start before any results exist —
        // selection weights are only derived after a completed refit.
        return Err(Error::Config("min-uniform-edges must be at least 1".into()));
    }
    let judgements_per_refit = merge_opt(shared.judgements_per_refit, cfg.judgements_per_refit, "judgements-per-refit", reporter);
    if judgements_per_refit == Some(0) {
        return Err(Error::Config("judgements-per-refit must be at least 1".into()));
    }
    let prior_tau2 = merge_opt(shared.prior_tau2, cfg.prior_tau2, "prior-tau2", reporter)
        .unwrap_or(DEFAULT_PRIOR_TAU2);
    if !prior_tau2.is_finite() || prior_tau2 <= 0.0 {
        return Err(Error::Config(format!("prior-tau2={prior_tau2}, must be finite and > 0")));
    }
    let bias_prior_tau2 = merge_opt(shared.bias_prior_tau2, cfg.bias_prior_tau2, "bias-prior-tau2", reporter)
        .unwrap_or(DEFAULT_BIAS_PRIOR_TAU2);
    if !bias_prior_tau2.is_finite() || bias_prior_tau2 <= 0.0 {
        return Err(Error::Config(format!("bias-prior-tau2={bias_prior_tau2}, must be finite and > 0")));
    }
    let live_top = merge_opt(shared.live_top, cfg.live_top, "live-top", reporter);
    let emit_interim_rankings = shared.emit_interim_rankings.unwrap_or(false);
    let save_successful_judgements = match (shared.save_successful_judgements.clone(), cfg.save_successful_judgements.clone()) {
        (Some(c), Some(f)) => {
            if c != f {
                reporter.line(&format!(
                    "Warning: --save-successful-judgements ({}) overrides config file value ({})",
                    c.display(), f.display()
                ));
            }
            Some(c)
        }
        (c @ Some(_), None) => c,
        (None, f) => f,
    };
    let save_prompt_text = merge_opt(shared.save_prompt_text, cfg.save_prompt_text, "save-prompt-text", reporter)
        .unwrap_or(false);
    let save_response_text = merge_opt(shared.save_response_text, cfg.save_response_text, "save-response-text", reporter)
        .unwrap_or(false);
    let save_reasoning_text = merge_opt(shared.save_reasoning_text, cfg.save_reasoning_text, "save-reasoning-text", reporter)
        .unwrap_or(false);
    if save_successful_judgements.is_none() {
        for (enabled, field) in [
            (save_prompt_text, "save-prompt-text"),
            (save_response_text, "save-response-text"),
            (save_reasoning_text, "save-reasoning-text"),
        ] {
            if enabled {
                return Err(Error::Config(format!("{field} requires save-successful-judgements")));
            }
        }
    }
    let output_format = merge_opt(shared.output_format, cfg.output_format, "output-format", reporter)
        .unwrap_or_else(crate::output::default_format);
    let verbose = merge_opt(shared.verbose, cfg.verbose, "verbose", reporter).unwrap_or(false);
    let save_failed_judgements = match (shared.save_failed_judgements.clone(), cfg.save_failed_judgements.clone()) {
        (Some(c), Some(f)) => {
            if c != f {
                reporter.line(&format!(
                    "Warning: --save-failed-judgements ({}) overrides config file value ({})",
                    c.display(), f.display()
                ));
            }
            Some(c)
        }
        (c @ Some(_), None) => c,
        (None, f) => f,
    };

    let seed = merge_opt(shared.seed, cfg.seed, "seed", reporter);

    // bias_prior: user specifies in probability space, we convert to logit
    let bias_prior = merge_opt(shared.bias_prior, cfg.bias_prior, "bias-prior", reporter)
        .unwrap_or(DEFAULT_BIAS_PRIOR);
    if !bias_prior.is_finite() || bias_prior <= 0.0 || bias_prior >= 1.0 {
        return Err(Error::Config("bias-prior must be greater than 0.0 and less than 1.0".into()));
    }
    let bias_prior_logit = (bias_prior / (1.0 - bias_prior)).ln();

    let deliberation_enabled = merge_opt(shared.deliberation, cfg.deliberation_enabled, "deliberation", reporter)
        .unwrap_or(true);

    if !deliberation_enabled && (shared.deliberation_length.is_some() || cfg.deliberation_length.is_some()) {
        reporter.line("Warning: deliberation_length is ignored when deliberation is disabled");
    }

    // Prompt template: inline override > CLI path > config path > built-in default
    let prompt_template = if let Some(raw) = inline_template {
        if uses_lineups {
            prompt::validate_lineup_template(raw, lineup_size).map_err(Error::Input)?;
        } else {
            prompt::validate_template(raw).map_err(Error::Input)?;
        }
        raw.to_string()
    } else {
        let cli_path = shared.prompt_template.clone();
        let cfg_path = cfg.prompt_template.as_ref().map(PathBuf::from);

        if let (Some(cp), Some(fp)) = (&cli_path, &cfg_path)
            && cp != fp
        {
            reporter.line(&format!(
                "Warning: --prompt-template ({}) overrides config file value ({})",
                cp.display(), fp.display()
            ));
        }

        let template_path = cli_path.or(cfg_path);
        match template_path {
            Some(path) if uses_lineups => prompt::load_lineup_template(&path, lineup_size)?,
            Some(path) => prompt::load_template(&path)?,
            None if uses_lineups && deliberation_enabled => prompt::default_lineup_template(lineup_size),
            None if uses_lineups => prompt::default_lineup_template_no_deliberation(lineup_size),
            None if deliberation_enabled => prompt::DEFAULT_TEMPLATE.to_string(),
            None => prompt::DEFAULT_TEMPLATE_NO_DELIBERATION.to_string(),
        }
    };

    Ok(ResolvedConfig {
        judgement_distribution,
        lineup_size,
        selection_sharpness,
        selection_top_k,
        selection_draws,
        selection_cutoff,
        selection_coverage,
        stop_confidence,
        retries,
        deliberation_length,
        deliberation_enabled,
        prompt_template,
        confidence_level,
        regularization_strength,
        bias_prior_logit,
        matchmaking_sharpness,
        min_uniform_edges,
        judgements_per_refit,
        prior_tau2,
        bias_prior_tau2,
        live_top,
        emit_interim_rankings,
        save_successful_judgements,
        save_prompt_text,
        save_response_text,
        save_reasoning_text,
        output_format,
        verbose,
        save_failed_judgements,
        seed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{JudgeConfig, NanojudgeConfig};
    use crate::report::SilentReporter;

    fn default_cli() -> ConfigArgs {
        ConfigArgs {
            api_key: None,
            logprobs: None,
            judgements_per_item: None,
            concurrency: None,
            min_logprob_coverage: None,
            verdict_temperature: None,
            judgement_distribution: None,
            lineup_size: None,
            selection_sharpness: None,
            selection_top_k: None,
            selection_draws: None,
            cutoff: None,
            coverage: None,
            stop_confidence: None,
            retries: None,
            deliberation_length: None,
            deliberation: None,
            prompt_template: None,
            confidence_level: None,
            regularization_strength: None,
            bias_prior: None,
            matchmaking_sharpness: None,
            min_uniform_edges: None,
            judgements_per_refit: None,
            prior_tau2: None,
            bias_prior_tau2: None,
            live_top: None,
            emit_interim_rankings: None,
            save_successful_judgements: None,
            save_prompt_text: None,
            save_response_text: None,
            save_reasoning_text: None,
            output_format: None,
            verbose: None,
            save_failed_judgements: None,
            seed: None,
        }
    }

    fn one_judge_config() -> NanojudgeConfig {
        NanojudgeConfig {
            judge: Some(vec![JudgeConfig {
                endpoint: "http://localhost:8000".into(),
                model: "test-model".into(),
                temperature: Some(0.7),
                max_tokens: Some(2048),
                ..Default::default()
            }]),
            ..Default::default()
        }
    }

    #[test]
    fn test_request_timeout_unset_waits_indefinitely() {
        let cli = default_cli();
        let mut cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].request_timeout, None);

        cfg.judge.as_mut().unwrap()[0].request_timeout_secs = Some(2.5);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].request_timeout, Some(Duration::from_millis(2500)));
    }

    #[test]
    fn test_max_tokens_optional_with_reasoning_off() {
        let cli = default_cli();
        let mut cfg = one_judge_config();
        let judge = &mut cfg.judge.as_mut().unwrap()[0];
        judge.max_tokens = None;
        judge.reasoning_effort = Some("none".into());
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].max_tokens, 2048);
    }

    #[test]
    fn test_max_tokens_default_without_deliberation_fits_the_verdict() {
        let cli = default_cli();
        let mut cfg = one_judge_config();
        let judge = &mut cfg.judge.as_mut().unwrap()[0];
        judge.max_tokens = None;
        judge.reasoning_effort = Some("none".into());
        let pairwise = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), false, 2, &SilentReporter).unwrap();
        assert_eq!(pairwise[0].max_tokens, NO_DELIBERATION_MAX_TOKENS);
        let lineup = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), false, 4, &SilentReporter).unwrap();
        assert_eq!(lineup[0].max_tokens, TOKENS_PER_RANKING_LINE * 4);
    }

    #[test]
    fn test_max_tokens_explicit_kept_without_deliberation() {
        let cli = default_cli();
        let cfg = one_judge_config();
        let pairwise = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), false, 2, &SilentReporter).unwrap();
        assert_eq!(pairwise[0].max_tokens, 2048);
        let lineup = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), false, 4, &SilentReporter).unwrap();
        assert_eq!(lineup[0].max_tokens, 2048);
    }

    #[test]
    fn test_min_logprob_coverage_default() {
        let cli = default_cli();
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].min_logprob_coverage, parse::DEFAULT_MIN_LOGPROB_COVERAGE);
    }

    #[test]
    fn test_min_logprob_coverage_from_cli() {
        let mut cli = default_cli();
        cli.min_logprob_coverage = Some(0.9);
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].min_logprob_coverage, 0.9);
    }

    #[test]
    fn test_min_logprob_coverage_from_config() {
        let cli = default_cli();
        let mut cfg = one_judge_config();
        cfg.min_logprob_coverage = Some(0.85);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].min_logprob_coverage, 0.85);
    }

    #[test]
    fn test_min_logprob_coverage_cli_overrides_config() {
        let mut cli = default_cli();
        cli.min_logprob_coverage = Some(0.9);
        let mut cfg = one_judge_config();
        cfg.min_logprob_coverage = Some(0.85);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].min_logprob_coverage, 0.9);
    }

    #[test]
    fn test_min_logprob_coverage_per_judge_overrides_global() {
        let mut cli = default_cli();
        cli.min_logprob_coverage = Some(0.9);
        let mut cfg = one_judge_config();
        cfg.judge.as_mut().unwrap()[0].min_logprob_coverage = Some(0.7);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].min_logprob_coverage, 0.7);
    }

    #[test]
    fn test_verdict_temperature_default_deliberation() {
        let cli = default_cli();
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, DEFAULT_VERDICT_TEMPERATURE_DELIBERATION);
    }

    #[test]
    fn test_verdict_temperature_default_no_deliberation() {
        let cli = default_cli();
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), false, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, DEFAULT_VERDICT_TEMPERATURE_NO_DELIBERATION);
    }

    #[test]
    fn test_verdict_temperature_from_cli() {
        let mut cli = default_cli();
        cli.verdict_temperature = Some(6.0);
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, 6.0);
    }

    #[test]
    fn test_verdict_temperature_from_config() {
        let cli = default_cli();
        let mut cfg = one_judge_config();
        cfg.verdict_temperature = Some(2.0);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, 2.0);
    }

    #[test]
    fn test_verdict_temperature_cli_overrides_config() {
        let mut cli = default_cli();
        cli.verdict_temperature = Some(6.0);
        let mut cfg = one_judge_config();
        cfg.verdict_temperature = Some(2.0);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, 6.0);
    }

    #[test]
    fn test_verdict_temperature_per_judge_overrides_global() {
        let mut cli = default_cli();
        cli.verdict_temperature = Some(6.0);
        let mut cfg = one_judge_config();
        cfg.judge.as_mut().unwrap()[0].verdict_temperature = Some(2.5);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, 2.5);
    }

    #[test]
    fn test_verdict_temperature_explicit_wins_in_no_deliberation_mode() {
        // An explicit global value applies as-is even when deliberation is off —
        // the mode-dependent default only kicks in when nothing is set.
        let cli = default_cli();
        let mut cfg = one_judge_config();
        cfg.verdict_temperature = Some(4.0);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), false, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].verdict_temperature, 4.0);
    }

    #[test]
    fn test_concurrency_from_cli() {
        let mut cli = default_cli();
        cli.concurrency = Some(32);
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].concurrency, 32);
    }

    #[test]
    fn test_concurrency_cli_overrides_config() {
        let mut cli = default_cli();
        cli.concurrency = Some(32);
        let mut cfg = one_judge_config();
        cfg.concurrency = Some(8);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].concurrency, 32);
    }

    #[test]
    fn test_logprobs_from_cli() {
        let mut cli = default_cli();
        cli.logprobs = Some(true);
        let cfg = one_judge_config();
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert!(judges[0].logprobs);
    }

    #[test]
    fn test_logprobs_cli_false_overrides_config() {
        let mut cli = default_cli();
        cli.logprobs = Some(false);
        let mut cfg = one_judge_config();
        cfg.logprobs = Some(true);
        let judges = resolve_judges(&cli, &cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).unwrap();
        assert!(!judges[0].logprobs);
    }

    #[test]
    fn test_deliberation_from_cli() {
        let mut cli = default_cli();
        cli.deliberation = Some(false);
        let cfg = NanojudgeConfig::default();
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert!(!resolved.deliberation_enabled);
    }

    #[test]
    fn test_deliberation_cli_overrides_config() {
        let mut cli = default_cli();
        cli.deliberation = Some(true);
        let cfg = NanojudgeConfig { deliberation_enabled: Some(false), ..Default::default() };
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert!(resolved.deliberation_enabled);
    }

    #[test]
    fn test_deliberation_from_config() {
        let cli = default_cli();
        let cfg = NanojudgeConfig { deliberation_enabled: Some(false), ..Default::default() };
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert!(!resolved.deliberation_enabled);
    }

    #[test]
    fn test_stop_confidence_absent_means_no_early_stop() {
        let cli = default_cli();
        let cfg = NanojudgeConfig::default();
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert_eq!(resolved.stop_confidence, None);
    }

    #[test]
    fn test_judgements_per_refit_is_literal() {
        let mut cli = default_cli();
        cli.judgements_per_refit = Some(3);
        let resolved = resolve_config(&cli, &NanojudgeConfig::default(), &SilentReporter).unwrap();
        assert_eq!(resolved.judgements_per_refit, Some(3));
    }

    #[test]
    fn test_stop_confidence_from_cli_with_top_heavy() {
        let mut cli = default_cli();
        cli.judgement_distribution = Some("top-heavy".into());
        cli.stop_confidence = Some(0.95);
        let cfg = NanojudgeConfig::default();
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert_eq!(resolved.stop_confidence, Some(0.95));
    }

    #[test]
    fn test_stop_confidence_cli_overrides_config() {
        let mut cli = default_cli();
        cli.judgement_distribution = Some("top-heavy".into());
        cli.stop_confidence = Some(0.99);
        let cfg = NanojudgeConfig { stop_confidence: Some(0.9), ..Default::default() };
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert_eq!(resolved.stop_confidence, Some(0.99));
    }

    #[test]
    fn test_judgement_distribution_defaults_to_top_heavy() {
        let cli = default_cli();
        let cfg = NanojudgeConfig::default();
        let resolved = resolve_config(&cli, &cfg, &SilentReporter).unwrap();
        assert_eq!(resolved.judgement_distribution, JudgementDistribution::TopHeavy);
    }

    #[test]
    fn test_validate_judge_sampling_params_accepts_valid_values() {
        assert!(validate_judge_sampling_params("m", 0.0, 0.0, None, None, 1).is_ok());
        assert!(validate_judge_sampling_params("m", 1.5, 0.05, Some(1.0), Some(-2.0), 2048).is_ok());
        assert!(validate_judge_sampling_params("m", 0.7, 0.1, Some(0.01), Some(2.0), 16).is_ok());
    }

    #[test]
    fn test_validate_judge_sampling_params_rejects_invalid_values() {
        for bad_temp in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_judge_sampling_params("m", bad_temp, 0.0, None, None, 16).unwrap_err();
            assert!(err.contains("temperature="), "{err}");
        }
        for bad_jitter in [-0.01, f64::NAN, f64::INFINITY] {
            let err = validate_judge_sampling_params("m", 0.7, bad_jitter, None, None, 16).unwrap_err();
            assert!(err.contains("temperature_jitter="), "{err}");
        }
        for bad_top_p in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY] {
            let err = validate_judge_sampling_params("m", 0.7, 0.0, Some(bad_top_p), None, 16).unwrap_err();
            assert!(err.contains("top_p="), "{err}");
        }
        for bad_penalty in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_judge_sampling_params("m", 0.7, 0.0, None, Some(bad_penalty), 16).unwrap_err();
            assert!(err.contains("presence_penalty="), "{err}");
        }
        let err = validate_judge_sampling_params("m", 0.7, 0.0, None, None, 0).unwrap_err();
        assert!(err.contains("max_tokens=0"), "{err}");
    }

    #[test]
    fn test_resolve_errors_return_config_variant() {
        let cli = default_cli();
        let empty = NanojudgeConfig::default();
        let err = resolve_judges(&cli, &empty, Some(Path::new("test.toml")), true, 2, &SilentReporter).err().unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");

        let mut bad_cli = default_cli();
        bad_cli.judgement_distribution = Some("uniform".into());
        bad_cli.stop_confidence = Some(0.95);
        let err = resolve_config(&bad_cli, &empty, &SilentReporter).err().unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("top-heavy"), "{err}");

        let mut openrouter_cfg = one_judge_config();
        openrouter_cfg.judge.as_mut().unwrap()[0].endpoint = "https://openrouter.ai/api/v1".into();
        let err = resolve_judges(&cli, &openrouter_cfg, Some(Path::new("test.toml")), true, 2, &SilentReporter).err().unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("OpenRouter"), "{err}");
    }

    #[test]
    fn test_in_memory_api_key_and_inline_prompt_template() {
        let mut cfg = one_judge_config();
        cfg.judge.as_mut().unwrap()[0].api_key = Some("per-judge-key".into());
        cfg.judge.as_mut().unwrap()[0].api_key_env = Some("NONEXISTENT_ENV_VAR_XYZ".into());
        let cli = ConfigArgs {
            api_key: Some("fallback-key".into()),
            ..Default::default()
        };
        // Direct in-memory api_key takes precedence over api_key_env and fallback.
        let judges = resolve_judges(&cli, &cfg, None, true, 2, &SilentReporter).unwrap();
        assert_eq!(judges[0].api_key.as_deref(), Some("per-judge-key"));

        // Inline prompt template overrides config path without reading disk and validates variables.
        let cfg_with_bad_path = NanojudgeConfig {
            prompt_template: Some("/nonexistent/template.txt".into()),
            ..Default::default()
        };
        let ok = resolve_config_with_template(
            &ConfigArgs::default(),
            &cfg_with_bad_path,
            Some("$criterion\n$option1\n$option2\nVerdict: Option 1"),
            &SilentReporter,
        )
        .unwrap();
        assert!(ok.prompt_template.contains("$option1"));

        let err = resolve_config_with_template(
            &ConfigArgs::default(),
            &NanojudgeConfig::default(),
            Some("missing required placeholders"),
            &SilentReporter,
        )
        .err()
        .unwrap();
        assert!(matches!(err, Error::Input(_)), "{err:?}");
    }

    #[test]
    fn test_empty_judge_endpoint_or_model_rejected() {
        let cli = ConfigArgs::default();

        let empty_model = NanojudgeConfig {
            judge: Some(vec![JudgeConfig {
                endpoint: "http://localhost:8000".into(),
                temperature: Some(0.0),
                reasoning_effort: Some("none".into()),
                ..Default::default()
            }]),
            ..Default::default()
        };
        let err = resolve_judges(&cli, &empty_model, None, false, 2, &SilentReporter)
            .err()
            .unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("empty model"), "{err}");

        let empty_endpoint = NanojudgeConfig {
            judge: Some(vec![JudgeConfig {
                endpoint: "   ".into(),
                model: "m".into(),
                temperature: Some(0.0),
                reasoning_effort: Some("none".into()),
                ..Default::default()
            }]),
            ..Default::default()
        };
        let err = resolve_judges(&cli, &empty_endpoint, None, false, 2, &SilentReporter)
            .err()
            .unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("endpoint cannot be empty"), "{err}");

        let non_http_endpoint = NanojudgeConfig {
            judge: Some(vec![JudgeConfig {
                endpoint: "mailto:user@example.com".into(),
                model: "m".into(),
                temperature: Some(0.0),
                reasoning_effort: Some("none".into()),
                ..Default::default()
            }]),
            ..Default::default()
        };
        let err = resolve_judges(&cli, &non_http_endpoint, None, false, 2, &SilentReporter)
            .err()
            .unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("http:// or https://"), "{err}");
    }

    #[test]
    fn test_temperature_jitter_ignored_without_deliberation_and_reasoning() {
        struct Capture(std::sync::Mutex<Vec<String>>);
        impl Reporter for Capture {
            fn line(&self, msg: &str) {
                self.0.lock().unwrap().push(msg.to_string());
            }
            fn raw(&self, text: &str) {
                self.0.lock().unwrap().push(text.to_string());
            }
        }

        let cli = ConfigArgs::default();
        let mut cfg = one_judge_config();
        cfg.judge.as_mut().unwrap()[0].temperature_jitter = Some(0.1);
        cfg.judge.as_mut().unwrap()[0].reasoning_effort = Some("none".into());

        // Verdict-only (deliberation off + reasoning off): jitter is zeroed and warned.
        let cap = Capture(std::sync::Mutex::new(Vec::new()));
        let judges = resolve_judges(&cli, &cfg, None, false, 2, &cap).unwrap();
        assert_eq!(judges[0].temperature_jitter, 0.0);
        let lines = cap.0.lock().unwrap();
        assert!(lines.iter().any(|l| l.contains("temperature_jitter is ignored")), "{lines:?}");

        // Deliberation on: jitter is preserved without warning.
        let cap = Capture(std::sync::Mutex::new(Vec::new()));
        let judges = resolve_judges(&cli, &cfg, None, true, 2, &cap).unwrap();
        assert_eq!(judges[0].temperature_jitter, 0.1);
        assert!(cap.0.lock().unwrap().is_empty());

        // Deliberation off, reasoning on: jitter is preserved without warning.
        cfg.judge.as_mut().unwrap()[0].reasoning_effort = None;
        let cap = Capture(std::sync::Mutex::new(Vec::new()));
        let judges = resolve_judges(&cli, &cfg, None, false, 2, &cap).unwrap();
        assert_eq!(judges[0].temperature_jitter, 0.1);
        assert!(cap.0.lock().unwrap().is_empty());
    }

    #[test]
    fn test_judge_weight_validation_handles_zero_and_large_finite_weights() {
        let cli = ConfigArgs::default();
        let make_two = |w1: f64, w2: f64| NanojudgeConfig {
            judge: Some(vec![
                JudgeConfig {
                    endpoint: "http://127.0.0.1:1".into(),
                    model: "one".into(),
                    weight: Some(w1),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                },
                JudgeConfig {
                    endpoint: "http://127.0.0.1:1".into(),
                    model: "two".into(),
                    weight: Some(w2),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                },
            ]),
            ..Default::default()
        };

        // All-zero weights must fail.
        let err = resolve_judges(&cli, &make_two(0.0, 0.0), None, false, 2, &SilentReporter)
            .err()
            .unwrap();
        assert!(matches!(err, Error::Config(_)), "{err:?}");
        assert!(err.to_string().contains("positive weight"), "{err}");

        // Large finite weights whose naive sum overflows f64 still validate cleanly.
        let judges = resolve_judges(&cli, &make_two(1e308, 1e308), None, false, 2, &SilentReporter)
            .unwrap();
        assert_eq!(judges.len(), 2);
        assert_eq!(judges[0].weight, 1e308);
        assert_eq!(judges[1].weight, 1e308);
    }
}
