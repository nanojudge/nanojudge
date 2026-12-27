/// OpenAI-compatible API client for LLM judgements.
use crate::parse::{
    LogprobContent, ParseResult, parse_response, parse_response_text, parse_lineup,
    parse_lineup_text,
};
use crate::report::Reporter;
use nanojudge_core::LineupVerdict;
use rand::Rng;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlmError {
    Retryable(String),
    Permanent(String),
    Fatal(String),
}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LlmError::Retryable(s) | LlmError::Permanent(s) | LlmError::Fatal(s) => f.write_str(s),
        }
    }
}

/// Failure returned by `judge_pair` / `judge_lineup` after retries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JudgementError {
    /// Request failed (permanent HTTP error or retries exhausted); the run
    /// records a failed judgement and continues.
    Failed { message: String, retries_used: usize },
    /// Endpoint broke a protocol invariant (missing logprobs, inconsistent
    /// token counts, conflicting reasoning fields); aborts the whole run.
    Fatal(String),
}

/// Latch for the first fatal endpoint error in a concurrent batch, waking the
/// collector immediately so remaining in-flight tasks can be aborted.
pub(crate) struct FatalSlot {
    msg: std::sync::OnceLock<String>,
    notify: tokio::sync::Notify,
}

impl FatalSlot {
    pub(crate) fn new() -> Self {
        Self {
            msg: std::sync::OnceLock::new(),
            notify: tokio::sync::Notify::new(),
        }
    }

    pub(crate) fn set(&self, msg: String) {
        if self.msg.set(msg).is_ok() {
            self.notify.notify_one();
        }
    }

    pub(crate) fn get(&self) -> Option<String> {
        self.msg.get().cloned()
    }

    pub(crate) async fn wait(&self) -> String {
        loop {
            if let Some(msg) = self.msg.get() {
                return msg.clone();
            }
            self.notify.notified().await;
        }
    }
}

pub(crate) fn truncate_for_log(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let truncated = &s[..s.floor_char_boundary(max)];
    format!("{}...[{} chars truncated]", truncated, s.len() - truncated.len())
}

pub(crate) fn format_api_error_value(err: &serde_json::Value) -> String {
    match err {
        serde_json::Value::String(s) => truncate_for_log(s, 500),
        other => truncate_for_log(&other.to_string(), 500),
    }
}

/// Describe a failed request, walking its `source()` chain so connection
/// refused, DNS, TLS, and body-read causes aren't hidden behind reqwest's
/// generic top-level message ("error sending request for url ...").
pub(crate) fn describe_request_error(e: &reqwest::Error, timeout: Option<Duration>) -> String {
    if let (Some(t), true) = (timeout, e.is_timeout()) {
        return format!("timed out after {}s (request_timeout_secs)", t.as_secs_f64());
    }
    let mut parts = vec![e.to_string()];
    let mut source = std::error::Error::source(e);
    while let Some(cause) = source {
        let s = cause.to_string();
        if !s.is_empty() && parts.last().map(String::as_str) != Some(s.as_str()) {
            parts.push(s);
        }
        source = cause.source();
    }
    parts.join(": ")
}

/// Configuration for the LLM endpoint.
#[derive(Clone)]
pub struct LlmConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub temperature: f64,
    /// Presence penalty: penalizes repeated tokens. Only sent if Some.
    pub presence_penalty: Option<f64>,
    /// Top-p (nucleus sampling). Only sent if Some.
    pub top_p: Option<f64>,
    /// When true, extract logprobs for continuous win probabilities.
    pub logprobs: bool,
    /// Maximum tokens in the LLM response.
    pub max_tokens: u32,
    /// Reasoning effort level, sent as `reasoning_effort` (e.g. "none" to turn reasoning off).
    pub reasoning_effort: Option<String>,
    pub chat_template_kwargs: Option<HashMap<String, serde_json::Value>>,
    /// OpenRouter provider routing options, sent as `provider`.
    pub provider: Option<HashMap<String, serde_json::Value>>,
    /// Whole-request limit, connect through response body. None waits indefinitely.
    pub request_timeout: Option<Duration>,
}

/// How many top logprobs runs ask for, per token, in logprobs mode.
pub(crate) const TOP_LOGPROBS: u8 = 10;

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f64,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    /// Controls the model's reasoning (e.g. "none" to turn it off).
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<HashMap<String, serde_json::Value>>,
    /// OpenRouter extension: provider routing options.
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<HashMap<String, serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Option<Vec<Choice>>,
    usage: Option<Usage>,
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    /// Includes reasoning tokens, when the model reasons.
    pub completion_tokens: u64,
    /// Should equal prompt_tokens + completion_tokens. Only used for checking.
    total_tokens: Option<u64>,
    completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct CompletionTokensDetails {
    reasoning_tokens: Option<u64>,
}

impl Usage {
    /// Tokens the model spent reasoning. None if the endpoint didn't report it.
    pub fn reasoning_tokens(&self) -> Option<u64> {
        self.completion_tokens_details.as_ref().and_then(|d| d.reasoning_tokens)
    }

    /// Tokens in the visible answer: completion tokens minus reasoning tokens.
    /// None when reasoning tokens weren't reported.
    pub fn visible_tokens(&self) -> Option<u64> {
        self.reasoning_tokens().map(|r| self.completion_tokens - r)
    }

    /// The `usage` object written to the judgements files.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens(),
            "visible_tokens": self.visible_tokens(),
        })
    }
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: Option<MessageContent>,
    logprobs: Option<ChoiceLogprobs>,
    finish_reason: Option<String>,
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct MessageContent {
    content: Option<String>,
    /// The model's reasoning text. Endpoints use one of these two names; a
    /// missing field and an explicit null both read as None.
    reasoning: Option<String>,
    reasoning_content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChoiceLogprobs {
    content: Option<Vec<LogprobContent>>,
}

/// Result of a single LLM judgement call.
pub struct PairJudgementResult {
    pub parse_result: ParseResult,
    /// The visible answer. None if the endpoint returned no content.
    pub response_text: Option<String>,
    /// The model's reasoning text. None if the endpoint returned none.
    pub reasoning_text: Option<String>,
    pub retries_used: usize,
    pub usage: Option<Usage>,
    /// True if the response was truncated due to hitting max_tokens.
    pub hit_max_tokens: bool,
}

/// Build the full chat completions URL from a user-provided endpoint.
///
/// Parses the URL and appends to its path component while preserving any query
/// parameters: if the endpoint has no path (just `scheme://host` or
/// `scheme://host:port`), assumes OpenAI-style and sets `/v1/chat/completions`;
/// otherwise appends `/chat/completions` to the existing path.
pub(crate) fn build_completions_url(endpoint: &str) -> String {
    let mut url = reqwest::Url::parse(endpoint)
        .expect("endpoint URL validated during config resolution");
    let trimmed = url.path().trim_end_matches('/');
    let new_path = if trimmed.is_empty() {
        "/v1/chat/completions".to_string()
    } else {
        format!("{trimmed}/chat/completions")
    };
    url.set_path(&new_path);
    url.to_string()
}

/// Apply normal jitter to temperature: N(1.0, jitter_std) clamped to [0.8, 1.2].
/// Uses Box-Muller transform to avoid an extra crate dependency.
/// Returns base unchanged if jitter_std is 0.0.
pub(crate) fn jittered_temperature(base: f64, jitter_std: f64, rng: &mut impl Rng) -> f64 {
    if jitter_std == 0.0 {
        return base;
    }
    let u1: f64 = rng.random::<f64>().max(1e-10);
    let u2: f64 = rng.random();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    let multiplier = (1.0 + jitter_std * z).clamp(0.8, 1.2);
    base * multiplier
}

/// Take the reasoning text from whichever of the two fields the endpoint used.
/// Both being set is an error: there's no way to tell which one is the model's
/// reasoning.
fn pick_reasoning(
    reasoning: Option<String>,
    reasoning_content: Option<String>,
) -> Result<Option<String>, String> {
    match (reasoning, reasoning_content) {
        (Some(_), Some(_)) => Err(
            "the response has both `reasoning` and `reasoning_content`; can't tell which is the model's reasoning".into(),
        ),
        (Some(r), None) | (None, Some(r)) => Ok(Some(r)),
        (None, None) => Ok(None),
    }
}

/// Check the token counts mean what we assume: total tokens are prompt plus
/// completion tokens, and reasoning tokens are part of completion tokens.
/// An endpoint that counts reasoning outside completion tokens fails one of
/// these on a reply that reasons, unless it also leaves reasoning out of the
/// total and reasons less than it answers.
fn check_token_counts(usage: &Usage) -> Result<(), String> {
    if let Some(total) = usage.total_tokens
        && total != usage.prompt_tokens + usage.completion_tokens
    {
        return Err(format!(
            "reported {total} total tokens but {} prompt + {} completion tokens; total tokens should be prompt plus completion tokens",
            usage.prompt_tokens, usage.completion_tokens
        ));
    }
    match usage.reasoning_tokens() {
        Some(r) if r > usage.completion_tokens => Err(format!(
            "reported {r} reasoning tokens but only {} completion tokens; reasoning tokens should be part of completion tokens",
            usage.completion_tokens
        )),
        _ => Ok(()),
    }
}

/// The parts of one LLM reply that the judgement files record.
pub struct LlmReply {
    /// The visible answer. None if the endpoint returned no content.
    pub content: Option<String>,
    /// The model's reasoning text. None if the endpoint returned none.
    pub reasoning: Option<String>,
    pub usage: Option<Usage>,
    /// True if the response was truncated due to hitting max_tokens.
    pub hit_max_tokens: bool,
    /// True if the provider ended the response with finish_reason == "content_filter".
    pub content_filtered: bool,
}

/// Send one chat request to the LLM and return the reply plus the token
/// logprobs (empty in text mode, on `content_filter`, or when no visible
/// content was emitted).
///
/// Classifies bad replies by cause:
/// - `finish_reason == "error"` is a transient provider failure (`LlmError::Retryable`),
///   whether or not partial text came back — never parsed as a verdict and never
///   misreported as missing logprobs.
/// - `finish_reason == "content_filter"` returns `Ok` with `content_filtered = true`
///   and empty logprobs (whether or not partial text came back) so callers never
///   parse a verdict, never blame logprobs, and still record the failure with its
///   text and token usage instead of retrying or counting a request error.
/// - Completely blank replies (no visible content and no reasoning) with
///   `finish_reason` other than `"length"` or `"content_filter"` are retried
///   (`LlmError::Retryable`).
/// - Empty visible content with either `finish_reason == "length"` or non-empty
///   reasoning (e.g. a reasoning model that spent all tokens thinking or put
///   its answer in the reasoning field) returns `Ok` with empty logprobs so
///   callers record an unparseable judgement with its reasoning and token usage
///   instead of retrying or blaming logprobs.
/// - Non-empty visible content when logprobs were requested but missing/empty,
///   both `reasoning` and `reasoning_content` set, or inconsistent token counts
///   return `LlmError::Fatal` (endpoint protocol violations).
async fn send_chat_raw(
    client: &Client,
    config: &LlmConfig,
    prompt: &str,
) -> Result<(LlmReply, Vec<LogprobContent>), LlmError> {
    let request = ChatCompletionRequest {
        model: config.model.clone(),
        messages: vec![ChatMessage {
            role: "user",
            content: prompt.to_string(),
        }],
        temperature: config.temperature,
        max_tokens: config.max_tokens,
        logprobs: if config.logprobs { Some(true) } else { None },
        top_logprobs: if config.logprobs { Some(TOP_LOGPROBS) } else { None },
        presence_penalty: config.presence_penalty,
        top_p: config.top_p,
        reasoning_effort: config.reasoning_effort.clone(),
        chat_template_kwargs: config.chat_template_kwargs.clone(),
        provider: config.provider.clone(),
    };

    let url = build_completions_url(&config.endpoint);

    let mut req_builder = client.post(&url).json(&request);
    if let Some(ref key) = config.api_key {
        req_builder = req_builder.bearer_auth(key);
    }
    if let Some(timeout) = config.request_timeout {
        req_builder = req_builder.timeout(timeout);
    }

    let resp = req_builder.send().await.map_err(|e| {
        LlmError::Retryable(format!("HTTP request failed: {}", describe_request_error(&e, config.request_timeout)))
    })?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        let msg = if body.trim().is_empty() {
            format!("LLM API returned {status}")
        } else {
            format!("LLM API returned {status}: {}", truncate_for_log(&body, 500))
        };
        return Err(if matches!(status.as_u16(), 408 | 409 | 425 | 429) || status.is_server_error() {
            LlmError::Retryable(msg)
        } else {
            LlmError::Permanent(msg)
        });
    }

    let body = resp.text().await.map_err(|e| {
        LlmError::Retryable(format!(
            "Failed to read LLM response body: {}",
            describe_request_error(&e, config.request_timeout)
        ))
    })?;
    if body.trim().is_empty() {
        return Err(LlmError::Retryable(
            "Empty HTTP 200 response body from LLM".into(),
        ));
    }

    let data: ChatCompletionResponse = serde_json::from_str(&body).map_err(|e| {
        LlmError::Retryable(format!(
            "Failed to parse LLM response JSON ({e}): {}",
            truncate_for_log(&body, 500)
        ))
    })?;

    if let Some(err) = data.error {
        return Err(LlmError::Retryable(format!(
            "LLM API returned error in 200 response: {}",
            format_api_error_value(&err)
        )));
    }

    let choices = data.choices.ok_or_else(|| {
        LlmError::Retryable(format!(
            "LLM response JSON missing choices: {}",
            truncate_for_log(&body, 500)
        ))
    })?;

    let choice = choices
        .into_iter()
        .next()
        .ok_or(LlmError::Retryable("No choices in LLM response".into()))?;

    // A mid-stream provider error invalidates the reply even if partial text
    // came back (and must not be misread as missing logprobs).
    if choice.finish_reason.as_deref() == Some("error") {
        let msg = match choice.error {
            Some(ref err) => format!(
                "LLM response ended with finish_reason: error: {}",
                format_api_error_value(err)
            ),
            None => "LLM response ended with finish_reason: error".into(),
        };
        return Err(LlmError::Retryable(msg));
    }
    if let Some(ref err) = choice.error {
        return Err(LlmError::Retryable(format!(
            "LLM choice returned error: {}",
            format_api_error_value(err)
        )));
    }

    let message = choice.message.ok_or_else(|| {
        LlmError::Retryable(format!(
            "LLM response choice missing message: {}",
            truncate_for_log(&body, 500)
        ))
    })?;
    let reasoning = pick_reasoning(message.reasoning, message.reasoning_content)
        .map_err(|e| LlmError::Fatal(format!("{}: {e}", config.model)))?;
    if let Some(ref usage) = data.usage {
        check_token_counts(usage)
            .map_err(|e| LlmError::Fatal(format!("{}: {e}", config.model)))?;
    }
    let hit_max_tokens = choice.finish_reason.as_deref() == Some("length");
    let content_filtered = choice.finish_reason.as_deref() == Some("content_filter");
    let has_content = message.content.as_deref().is_some_and(|s| !s.is_empty());
    let has_reasoning = reasoning.as_deref().is_some_and(|s| !s.is_empty());

    // A completely blank reply (no visible content, no reasoning, and not cut
    // off by max_tokens or content_filter) is a blank provider response, not a
    // missing-logprobs protocol violation and not something to silently accept
    // as a parse miss. Reasoning-only and content-filtered replies fall through
    // as unparseable so their text/reasoning and token usage are preserved
    // without paying for repeated retries.
    if !has_content && !has_reasoning && !hit_max_tokens && !content_filtered {
        let reason = choice.finish_reason.as_deref().unwrap_or("none");
        return Err(LlmError::Retryable(format!(
            "Empty response from LLM (finish_reason: {reason})"
        )));
    }

    // Only expect token logprobs when visible content was actually emitted and
    // not blocked by content_filter: if no visible content was produced (e.g.
    // reasoning-only or max_tokens exhausted during thinking) or the reply was
    // content-filtered mid-stream, there are no trustworthy content logprobs to
    // parse as a verdict.
    let logprobs = if config.logprobs && has_content && !content_filtered {
        let lp = choice.logprobs.and_then(|lp| lp.content).unwrap_or_default();
        if lp.is_empty() {
            return Err(LlmError::Fatal(format!(
                "{} returned no logprobs. If your endpoint does not support logprobs, disable logprobs in your config.",
                config.model
            )));
        }
        lp
    } else {
        Vec::new()
    };

    let reply = LlmReply {
        content: message.content,
        reasoning,
        usage: data.usage,
        hit_max_tokens,
        content_filtered,
    };
    Ok((reply, logprobs))
}

/// Send one HTTP request to the LLM and parse the pairwise verdict.
/// Returns Ok when the model produced a reply (even if the verdict is
/// unparseable, truncated with `finish_reason == "length"` when
/// `deliberation_enabled` is true or `config.reasoning_effort` is not
/// `"none"`, or `finish_reason == "content_filter"`).
/// Returns Err on HTTP/network, blank-response, or endpoint-protocol failures.
pub async fn send_pair_judgement_request(
    client: &Client,
    config: &LlmConfig,
    prompt: &str,
    min_logprob_coverage: f64,
    deliberation_enabled: bool,
) -> Result<(ParseResult, LlmReply), LlmError> {
    let (reply, logprobs) = send_chat_raw(client, config, prompt).await?;

    // With deliberation enabled or reasoning active (`reasoning_effort` !=
    // "none"), analysis/thinking comes before the final verdict, so a truncated
    // (`finish_reason == "length"`) reply cannot be trusted (it may have
    // mentioned a tentative verdict mid-analysis or mid-thought before
    // reconsidering). With deliberation disabled and `reasoning_effort ==
    // "none"`, the verdict comes first and the tight default `max_tokens` cap
    // may legitimately clip a chatty model's trailing explanation after the
    // verdict is already complete.
    let reject_truncated =
        deliberation_enabled || config.reasoning_effort.as_deref() != Some("none");
    let parse_result = if reply.content_filtered || (reject_truncated && reply.hit_max_tokens) {
        ParseResult { category_probs: None, logprob_coverage: None }
    } else if config.logprobs {
        parse_response(&logprobs, min_logprob_coverage)
    } else {
        match &reply.content {
            Some(content) => parse_response_text(content),
            None => ParseResult { category_probs: None, logprob_coverage: None },
        }
    };

    Ok((parse_result, reply))
}

/// Backoff delay before retrying after a retryable HTTP/network failure:
/// 1s, 4s, 16s, then capped at 32s.
fn retry_backoff(attempt: usize) -> Duration {
    let secs = match attempt {
        0 => 1,
        1 => 4,
        2 => 16,
        _ => 32,
    };
    Duration::from_secs(secs)
}

/// Send a built pair prompt to the LLM, with retries on transient errors.
/// `item1_name` and `item2_name` only label retry messages.
///
/// Retries up to `max_retries` times with exponential backoff (1s, 4s, 16s, capped at 32s).
/// Retries transient HTTP/network and blank-response errors — unparseable verdicts do not retry.
#[allow(clippy::too_many_arguments)]
pub async fn judge_pair(
    client: &Client,
    config: &LlmConfig,
    prompt: &str,
    item1_name: &str,
    item2_name: &str,
    min_logprob_coverage: f64,
    deliberation_enabled: bool,
    max_retries: usize,
    verbose: bool,
    judge_name: &str,
    reporter: &dyn Reporter,
) -> Result<PairJudgementResult, JudgementError> {
    let mut last_err = String::new();
    for attempt in 0..=max_retries {
        match send_pair_judgement_request(
            client,
            config,
            prompt,
            min_logprob_coverage,
            deliberation_enabled,
        )
        .await
        {
            Ok((parse_result, reply)) => {
                return Ok(PairJudgementResult {
                    parse_result,
                    response_text: reply.content,
                    reasoning_text: reply.reasoning,
                    retries_used: attempt,
                    usage: reply.usage,
                    hit_max_tokens: reply.hit_max_tokens,
                });
            }
            Err(LlmError::Fatal(e)) => {
                return Err(JudgementError::Fatal(e));
            }
            Err(LlmError::Permanent(e)) => {
                return Err(JudgementError::Failed {
                    message: e,
                    retries_used: attempt,
                });
            }
            Err(LlmError::Retryable(e)) => {
                last_err = e;
                if attempt < max_retries {
                    if verbose {
                        reporter.line(&format!(
                            "  Retry {}/{} for {} vs {} [{}]: {}",
                            attempt + 1, max_retries,
                            truncate_for_log(item1_name, 200),
                            truncate_for_log(item2_name, 200),
                            judge_name, last_err
                        ));
                    }
                    tokio::time::sleep(retry_backoff(attempt)).await;
                }
            }
        }
    }

    Err(JudgementError::Failed {
        message: last_err,
        retries_used: max_retries,
    })
}

/// Result of a single lineup judgement call.
pub struct LineupJudgementResult {
    /// The judge's ranking and place probabilities, indexing into the lineup's
    /// presentation order (slot A first). None if the response was unparseable,
    /// truncated (`hit_max_tokens`), or content-filtered.
    pub verdict: Option<LineupVerdict>,
    /// Minimum unplaced-option probability mass across the checked places
    /// (`0..lineup_size - 1`). Some in logprobs mode when parsing succeeds;
    /// None in text mode or on failure.
    pub logprob_coverage: Option<f64>,
    /// The visible answer. None if the endpoint returned no content.
    pub response_text: Option<String>,
    /// The model's reasoning text. None if the endpoint returned none.
    pub reasoning_text: Option<String>,
    pub retries_used: usize,
    pub usage: Option<Usage>,
    pub hit_max_tokens: bool,
}

/// Send one HTTP request for a lineup judgement and parse the response into a
/// verdict over the lineup's options. Returns Err only on HTTP/network,
/// blank-response, or endpoint-protocol failures; an unparseable, truncated
/// (`finish_reason == "length"`), or content-filtered ranking yields `Ok` with
/// `verdict = None`.
async fn send_lineup_judgement_request(
    client: &Client,
    config: &LlmConfig,
    prompt: &str,
    lineup_size: usize,
    min_logprob_coverage: f64,
) -> Result<(Option<LineupVerdict>, Option<f64>, LlmReply), LlmError> {
    let (reply, logprobs) = send_chat_raw(client, config, prompt).await?;

    // A truncated (`finish_reason == "length"`) or content-filtered response
    // cannot be trusted to hold a finished final ranking (e.g. an ordinal
    // walkthrough cut off before the ranking block), so treat it as a parse
    // failure.
    let (verdict, logprob_coverage) = if reply.hit_max_tokens || reply.content_filtered {
        (None, None)
    } else if config.logprobs {
        match parse_lineup(&logprobs, lineup_size, min_logprob_coverage) {
            Some(parsed) => (Some(parsed.verdict), Some(parsed.logprob_coverage)),
            None => (None, None),
        }
    } else {
        let verdict = reply
            .content
            .as_deref()
            .and_then(|content| parse_lineup_text(content, lineup_size));
        (verdict, None)
    };

    Ok((verdict, logprob_coverage, reply))
}

/// Send a built lineup prompt of `lineup_size` options to the LLM, with
/// retries on transient errors. Mirrors `judge_pair`: retries transient
/// HTTP/network and blank-response errors, never an unparseable ranking.
#[allow(clippy::too_many_arguments)]
pub async fn judge_lineup(
    client: &Client,
    config: &LlmConfig,
    prompt: &str,
    lineup_size: usize,
    min_logprob_coverage: f64,
    max_retries: usize,
    verbose: bool,
    judge_name: &str,
    reporter: &dyn Reporter,
) -> Result<LineupJudgementResult, JudgementError> {
    let mut last_err = String::new();
    for attempt in 0..=max_retries {
        match send_lineup_judgement_request(client, config, prompt, lineup_size, min_logprob_coverage).await {
            Ok((verdict, logprob_coverage, reply)) => {
                return Ok(LineupJudgementResult {
                    verdict,
                    logprob_coverage,
                    response_text: reply.content,
                    reasoning_text: reply.reasoning,
                    retries_used: attempt,
                    usage: reply.usage,
                    hit_max_tokens: reply.hit_max_tokens,
                });
            }
            Err(LlmError::Fatal(e)) => {
                return Err(JudgementError::Fatal(e));
            }
            Err(LlmError::Permanent(e)) => {
                return Err(JudgementError::Failed {
                    message: e,
                    retries_used: attempt,
                });
            }
            Err(LlmError::Retryable(e)) => {
                last_err = e;
                if attempt < max_retries {
                    if verbose {
                        reporter.line(&format!(
                            "  Retry {}/{} for lineup [{}]: {}",
                            attempt + 1, max_retries, judge_name, last_err
                        ));
                    }
                    tokio::time::sleep(retry_backoff(attempt)).await;
                }
            }
        }
    }

    Err(JudgementError::Failed {
        message: last_err,
        retries_used: max_retries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_retry_backoff_schedule_and_cap() {
        assert_eq!(retry_backoff(0), Duration::from_secs(1));
        assert_eq!(retry_backoff(1), Duration::from_secs(4));
        assert_eq!(retry_backoff(2), Duration::from_secs(16));
        assert_eq!(retry_backoff(3), Duration::from_secs(32));
        assert_eq!(retry_backoff(32), Duration::from_secs(32));
        assert_eq!(retry_backoff(usize::MAX), Duration::from_secs(32));
    }

    #[test]
    fn test_jittered_temperature_no_jitter() {
        let mut rng = rand::rng();
        assert_eq!(jittered_temperature(0.7, 0.0, &mut rng), 0.7);
        assert_eq!(jittered_temperature(1.0, 0.0, &mut rng), 1.0);
        assert_eq!(jittered_temperature(0.0, 0.0, &mut rng), 0.0);
    }

    #[test]
    fn test_jittered_temperature_stays_in_range() {
        let mut rng = rand::rng();
        let base = 0.7;
        for _ in 0..1000 {
            let result = jittered_temperature(base, 0.1, &mut rng);
            assert!(result >= base * 0.8, "result {result} < {}", base * 0.8);
            assert!(result <= base * 1.2, "result {result} > {}", base * 1.2);
        }
    }

    #[test]
    fn test_jittered_temperature_high_jitter_still_clamped() {
        let mut rng = rand::rng();
        let base = 1.0;
        for _ in 0..1000 {
            let result = jittered_temperature(base, 10.0, &mut rng);
            assert!(result >= base * 0.8);
            assert!(result <= base * 1.2);
        }
    }

    fn usage(json: &str) -> Usage {
        serde_json::from_str(json).unwrap()
    }

    fn message(json: &str) -> MessageContent {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn test_usage_reasoning_tokens_reported() {
        let u = usage(r#"{"prompt_tokens": 13, "completion_tokens": 26,
            "completion_tokens_details": {"reasoning_tokens": 19}}"#);
        assert_eq!(u.reasoning_tokens(), Some(19));
        assert_eq!(u.visible_tokens(), Some(7));
    }

    #[test]
    fn test_usage_zero_reasoning_tokens_is_not_null() {
        let u = usage(r#"{"prompt_tokens": 13, "completion_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 0}}"#);
        let j = u.to_json();
        assert_eq!(j["reasoning_tokens"], serde_json::json!(0));
        assert_eq!(j["visible_tokens"], serde_json::json!(12));
    }

    #[test]
    fn test_usage_reasoning_tokens_not_reported() {
        for json in [
            r#"{"prompt_tokens": 5, "completion_tokens": 9}"#,
            r#"{"prompt_tokens": 5, "completion_tokens": 9, "completion_tokens_details": null}"#,
            r#"{"prompt_tokens": 5, "completion_tokens": 9, "completion_tokens_details": {}}"#,
            r#"{"prompt_tokens": 5, "completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": null}}"#,
        ] {
            let j = usage(json).to_json();
            assert!(j["reasoning_tokens"].is_null(), "{json}");
            assert!(j["visible_tokens"].is_null(), "{json}");
            assert_eq!(j["completion_tokens"], serde_json::json!(9));
        }
    }

    #[test]
    fn test_check_token_counts_reasoning() {
        let within = usage(r#"{"prompt_tokens": 1, "completion_tokens": 10,
            "completion_tokens_details": {"reasoning_tokens": 10}}"#);
        assert!(check_token_counts(&within).is_ok());
        let over = usage(r#"{"prompt_tokens": 1, "completion_tokens": 10,
            "completion_tokens_details": {"reasoning_tokens": 11}}"#);
        assert!(check_token_counts(&over).is_err());
        let unreported = usage(r#"{"prompt_tokens": 1, "completion_tokens": 10}"#);
        assert!(check_token_counts(&unreported).is_ok());
    }

    #[test]
    fn test_check_token_counts_total() {
        // Gemini's reply from OpenRouter: reasoning inside completion.
        let matching = usage(r#"{"prompt_tokens": 10, "completion_tokens": 174, "total_tokens": 184,
            "completion_tokens_details": {"reasoning_tokens": 162}}"#);
        assert!(check_token_counts(&matching).is_ok());
        // Reasoning counted outside completion but inside the total.
        let separate = usage(r#"{"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 184,
            "completion_tokens_details": {"reasoning_tokens": 162}}"#);
        assert!(check_token_counts(&separate).is_err());
        let off_by_one = usage(r#"{"prompt_tokens": 10, "completion_tokens": 174, "total_tokens": 185}"#);
        assert!(check_token_counts(&off_by_one).is_err());
        let unreported = usage(r#"{"prompt_tokens": 10, "completion_tokens": 174}"#);
        assert!(check_token_counts(&unreported).is_ok());
        let null = usage(r#"{"prompt_tokens": 10, "completion_tokens": 174, "total_tokens": null}"#);
        assert!(check_token_counts(&null).is_ok());
    }

    #[test]
    fn test_message_missing_and_null_fields_are_none() {
        let missing = message(r#"{"role": "assistant"}"#);
        assert_eq!(missing.content, None);
        assert_eq!(missing.reasoning, None);
        assert_eq!(missing.reasoning_content, None);
        let null = message(r#"{"content": null, "reasoning": null, "reasoning_content": null}"#);
        assert_eq!(null.content, None);
        assert_eq!(null.reasoning, None);
        assert_eq!(null.reasoning_content, None);
    }

    #[test]
    fn test_message_empty_strings_stay_empty() {
        let m = message(r#"{"content": "", "reasoning": ""}"#);
        assert_eq!(m.content.as_deref(), Some(""));
        assert_eq!(pick_reasoning(m.reasoning, m.reasoning_content), Ok(Some(String::new())));
    }

    #[test]
    fn test_pick_reasoning() {
        let s = |t: &str| Some(t.to_string());
        assert_eq!(pick_reasoning(s("a"), None), Ok(s("a")));
        assert_eq!(pick_reasoning(None, s("b")), Ok(s("b")));
        assert_eq!(pick_reasoning(None, None), Ok(None));
        assert!(pick_reasoning(s("a"), s("b")).is_err());
        // An empty string still counts as present.
        assert!(pick_reasoning(s(""), s("b")).is_err());
    }

    #[test]
    fn test_build_url_bare_host() {
        assert_eq!(
            build_completions_url("http://localhost:8000"),
            "http://localhost:8000/v1/chat/completions"
        );
    }

    #[test]
    fn test_build_url_bare_host_trailing_slash() {
        assert_eq!(
            build_completions_url("http://localhost:8000/"),
            "http://localhost:8000/v1/chat/completions"
        );
    }

    #[test]
    fn test_build_url_with_v1() {
        assert_eq!(
            build_completions_url("http://localhost:8000/v1"),
            "http://localhost:8000/v1/chat/completions"
        );
    }

    #[test]
    fn test_build_url_with_v1_trailing_slash() {
        assert_eq!(
            build_completions_url("http://localhost:8000/v1/"),
            "http://localhost:8000/v1/chat/completions"
        );
    }

    #[test]
    fn test_build_url_openai() {
        assert_eq!(
            build_completions_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/chat/completions"
        );
    }

    #[test]
    fn test_build_url_openrouter() {
        assert_eq!(
            build_completions_url("https://openrouter.ai/api/v1"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
    }

    #[test]
    fn test_build_url_deepinfra() {
        // The bug: path after /v1 used to get /v1 appended again
        assert_eq!(
            build_completions_url("https://api.deepinfra.com/v1/openai"),
            "https://api.deepinfra.com/v1/openai/chat/completions"
        );
    }

    #[test]
    fn test_build_url_preserves_query_on_host_and_path() {
        assert_eq!(
            build_completions_url("http://127.0.0.1:8080?api-version=2025"),
            "http://127.0.0.1:8080/v1/chat/completions?api-version=2025"
        );
        assert_eq!(
            build_completions_url("http://127.0.0.1:8080/?api-version=2025"),
            "http://127.0.0.1:8080/v1/chat/completions?api-version=2025"
        );
        assert_eq!(
            build_completions_url("http://127.0.0.1:8080/api?api-version=2025"),
            "http://127.0.0.1:8080/api/chat/completions?api-version=2025"
        );
        assert_eq!(
            build_completions_url("https://example.com/openai/deployments/gpt/?api-version=2025&foo=bar"),
            "https://example.com/openai/deployments/gpt/chat/completions?api-version=2025&foo=bar"
        );
        assert_eq!(
            build_completions_url("http://127.0.0.1:8080/my%20api?api-version=2025"),
            "http://127.0.0.1:8080/my%20api/chat/completions?api-version=2025"
        );
    }

    #[tokio::test]
    async fn test_request_target_preserves_endpoint_query_over_wire() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        for (suffix, expected_target) in [
            ("?api-version=2025", "/v1/chat/completions?api-version=2025"),
            ("/api?api-version=2025", "/api/chat/completions?api-version=2025"),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let body = r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).await.unwrap();
                let req_line = String::from_utf8_lossy(&buf[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string();
                let _ = stream.write_all(resp.as_bytes()).await;
                req_line
            });

            let client = Client::new();
            let config = LlmConfig {
                endpoint: format!("http://127.0.0.1:{port}{suffix}"),
                model: "local".to_string(),
                api_key: None,
                temperature: 0.0,
                presence_penalty: None,
                top_p: None,
                logprobs: false,
                max_tokens: 16,
                reasoning_effort: Some("none".to_string()),
                chat_template_kwargs: None,
                provider: None,
                request_timeout: None,
            };
            let (parsed, _) = send_pair_judgement_request(&client, &config, "prompt", 0.95, false)
                .await
                .unwrap();
            assert_eq!(parsed.category_probs, Some([1.0, 0.0]));
            let req_line = server.await.unwrap();
            assert_eq!(
                req_line,
                format!("POST {expected_target} HTTP/1.1"),
                "suffix={suffix}"
            );
        }
    }

    #[tokio::test]
    async fn test_lineup_rejects_truncated_response_even_with_ordinal_walkthrough() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn run_one(content: &str, finish_reason: &str) -> (Option<LineupVerdict>, Option<f64>, LlmReply) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let body = serde_json::json!({
                "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let _ = stream.write_all(resp.as_bytes()).await;
            });

            let client = Client::new();
            let config = LlmConfig {
                endpoint: format!("http://127.0.0.1:{port}"),
                model: "mock".to_string(),
                api_key: None,
                temperature: 0.0,
                presence_penalty: None,
                top_p: None,
                logprobs: false,
                max_tokens: 48,
                reasoning_effort: Some("none".to_string()),
                chat_template_kwargs: None,
                provider: None,
                request_timeout: None,
            };
            let result = send_lineup_judgement_request(&client, &config, "prompt", 3, 0.95)
                .await
                .unwrap();
            server.await.unwrap();
            result
        }

        // Ordinal walkthrough cut off by max_tokens must yield verdict = None.
        let walkthrough = "Let me look at each:\n\
                           First: Option A: apple pie, rich\n\
                           Second: Option B: sponge cake\n\
                           Third: Option C: ice cream\n\n\
                           The apple pie is";
        let (verdict, coverage, reply) = run_one(walkthrough, "length").await;
        assert!(verdict.is_none());
        assert!(coverage.is_none());
        assert!(reply.hit_max_tokens);

        // Complete ranking with finish_reason "stop" still parses.
        let complete = "First place is Option C\nSecond place is Option B\nThird place is Option A";
        let (verdict, coverage, reply) = run_one(complete, "stop").await;
        assert_eq!(
            verdict,
            Some(LineupVerdict { ranking: vec![2, 1, 0], place_probs: vec![1.0, 1.0] })
        );
        assert!(coverage.is_none());
        assert!(!reply.hit_max_tokens);
        assert!(!reply.content_filtered);

        // Complete ranking cut off by content_filter must yield verdict = None.
        let (verdict, coverage, reply) = run_one(complete, "content_filter").await;
        assert!(verdict.is_none());
        assert!(coverage.is_none());
        assert!(!reply.hit_max_tokens);
        assert!(reply.content_filtered);
    }

    #[tokio::test]
    async fn test_pair_request_rejects_truncated_and_filtered_responses() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn run_one(
            body: serde_json::Value,
            logprobs: bool,
            deliberation_enabled: bool,
            reasoning_effort: Option<&str>,
        ) -> (ParseResult, LlmReply) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let body_str = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_str.len(),
                body_str
            );
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let _ = stream.write_all(resp.as_bytes()).await;
            });

            let client = Client::new();
            let config = LlmConfig {
                endpoint: format!("http://127.0.0.1:{port}"),
                model: "test".to_string(),
                api_key: None,
                temperature: 0.0,
                max_tokens: 64,
                logprobs,
                reasoning_effort: reasoning_effort.map(String::from),
                provider: None,
                top_p: None,
                presence_penalty: None,
                chat_template_kwargs: None,
                request_timeout: None,
            };
            let result = send_pair_judgement_request(
                &client,
                &config,
                "prompt",
                0.95,
                deliberation_enabled,
            )
            .await
            .unwrap();
            server.await.unwrap();
            result
        }

        // Deliberation ON: truncated text with a mid-deliberation verdict must
        // be rejected.
        let truncated_text = "My initial assessment would be Verdict: Option 1. \
                              However, upon reconsidering the evidence for Option 2, I";
        let (parsed, reply) = run_one(
            serde_json::json!({
                "choices": [{
                    "message": { "content": truncated_text },
                    "finish_reason": "length"
                }]
            }),
            false,
            true,
            Some("none"),
        )
        .await;
        assert!(parsed.category_probs.is_none());
        assert!(parsed.logprob_coverage.is_none());
        assert!(reply.hit_max_tokens);

        // Deliberation ON: truncated logprobs response with an early verdict
        // must also be rejected.
        let (parsed, reply) = run_one(
            serde_json::json!({
                "choices": [{
                    "message": { "content": truncated_text },
                    "finish_reason": "length",
                    "logprobs": {
                        "content": [
                            {"token": "Verdict: Option "},
                            {"token": "1", "top_logprobs": [{"token": "1", "logprob": 0.0}]}
                        ]
                    }
                }]
            }),
            true,
            true,
            Some("none"),
        )
        .await;
        assert!(parsed.category_probs.is_none());
        assert!(parsed.logprob_coverage.is_none());
        assert!(reply.hit_max_tokens);

        // Deliberation OFF with reasoning active (`reasoning_effort` != "none"):
        // truncated thinking text mentioning a tentative verdict must be rejected.
        let truncated_thinking = "<think>First glance says Verdict: Option 1, wait actually";
        for effort in [None, Some("low")] {
            let (parsed, reply) = run_one(
                serde_json::json!({
                    "choices": [{
                        "message": { "content": truncated_thinking },
                        "finish_reason": "length"
                    }]
                }),
                false,
                false,
                effort,
            )
            .await;
            assert!(parsed.category_probs.is_none());
            assert!(parsed.logprob_coverage.is_none());
            assert!(reply.hit_max_tokens);
        }

        // Deliberation OFF with reasoning OFF (`reasoning_effort == "none"`):
        // a chatty model cut off after stating its verdict on line 1 is still accepted.
        let chatty_truncated = "Verdict: Option 1\n\nOption 1 is better because";
        let (parsed, reply) = run_one(
            serde_json::json!({
                "choices": [{
                    "message": { "content": chatty_truncated },
                    "finish_reason": "length"
                }]
            }),
            false,
            false,
            Some("none"),
        )
        .await;
        assert_eq!(parsed.category_probs, Some([1.0, 0.0]));
        assert!(reply.hit_max_tokens);

        // Complete response with finish_reason "stop" still parses.
        let (parsed, reply) = run_one(
            serde_json::json!({
                "choices": [{
                    "message": { "content": "Verdict: Option 2" },
                    "finish_reason": "stop"
                }]
            }),
            false,
            true,
            Some("none"),
        )
        .await;
        assert_eq!(parsed.category_probs, Some([0.0, 1.0]));
        assert!(!reply.hit_max_tokens);
        assert!(!reply.content_filtered);

        // Content-filtered response is always rejected regardless of mode.
        for deliberation_enabled in [true, false] {
            let (parsed, reply) = run_one(
                serde_json::json!({
                    "choices": [{
                        "message": { "content": "Verdict: Option 2" },
                        "finish_reason": "content_filter"
                    }]
                }),
                false,
                deliberation_enabled,
                Some("none"),
            )
            .await;
            assert!(parsed.category_probs.is_none());
            assert!(!reply.hit_max_tokens);
            assert!(reply.content_filtered);
        }
    }

    #[tokio::test]
    async fn test_empty_and_missing_logprobs_replies_classified_distinctly() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn run_one(body: serde_json::Value, logprobs: bool) -> Result<(ParseResult, LlmReply), LlmError> {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let body_str = body.to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_str.len(),
                body_str
            );
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let _ = stream.write_all(resp.as_bytes()).await;
            });

            let client = Client::new();
            let config = LlmConfig {
                endpoint: format!("http://127.0.0.1:{port}"),
                model: "mock".to_string(),
                api_key: None,
                temperature: 0.0,
                presence_penalty: None,
                top_p: None,
                logprobs,
                max_tokens: 16,
                reasoning_effort: Some("none".to_string()),
                chat_template_kwargs: None,
                provider: None,
                request_timeout: None,
            };
            let result = send_pair_judgement_request(&client, &config, "prompt", 0.95, true).await;
            server.await.unwrap();
            result
        }

        // 1. Visible text returned without logprobs is still a Fatal protocol error.
        for finish_reason in ["stop", "length"] {
            let err = run_one(
                serde_json::json!({
                    "choices": [{"message": {"content": "Verdict: Option 1"}, "finish_reason": finish_reason}]
                }),
                true,
            )
            .await
            .err()
            .expect("missing logprobs on non-empty content must fail");
            assert!(
                matches!(err, LlmError::Fatal(ref s) if s.contains("returned no logprobs")),
                "finish_reason={finish_reason}: {err:?}"
            );
        }

        // 2. finish_reason "error" is Retryable whether empty or carrying partial text,
        //    and blank non-length/non-filtered replies are Retryable — in both modes.
        for logprobs in [true, false] {
            for content in [serde_json::json!(""), serde_json::Value::Null, serde_json::json!("Verdict: Option 1")] {
                let err = run_one(
                    serde_json::json!({
                        "choices": [{"message": {"content": content}, "finish_reason": "error"}]
                    }),
                    logprobs,
                )
                .await
                .err()
                .expect("finish_reason error must fail");
                assert!(
                    matches!(err, LlmError::Retryable(ref s) if s.contains("finish_reason: error")),
                    "logprobs={logprobs}, content={content}: {err:?}"
                );
            }

            for (content, finish_reason) in [
                (serde_json::json!(""), serde_json::json!("stop")),
                (serde_json::Value::Null, serde_json::Value::Null),
            ] {
                let err = run_one(
                    serde_json::json!({
                        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}]
                    }),
                    logprobs,
                )
                .await
                .err()
                .expect("blank non-length reply must be an error");
                assert!(
                    matches!(err, LlmError::Retryable(ref s) if s.contains("Empty response from LLM")),
                    "logprobs={logprobs}, finish_reason={finish_reason}: {err:?}"
                );
            }

            // finish_reason "content_filter" returns Ok with no verdict (so text and usage
            // are preserved in failed-judgements, not retried, not Fatal, and never parsed
            // even if partial content or logprobs contain a verdict).
            for content in [serde_json::json!(""), serde_json::Value::Null, serde_json::json!("Verdict: Option 1")] {
                let (parsed, reply) = run_one(
                    serde_json::json!({
                        "choices": [{
                            "message": {"content": content},
                            "finish_reason": "content_filter",
                            "logprobs": {
                                "content": [
                                    {"token": "Verdict: Option "},
                                    {"token": "1", "top_logprobs": [{"token": "1", "logprob": 0.0}]}
                                ]
                            }
                        }],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 4}
                    }),
                    logprobs,
                )
                .await
                .expect("finish_reason content_filter must return unparseable Ok, not an error");
                assert!(parsed.category_probs.is_none(), "logprobs={logprobs}, content={content}");
                assert!(parsed.logprob_coverage.is_none());
                assert!(reply.content_filtered);
                assert!(!reply.hit_max_tokens);
                assert_eq!(reply.content.as_deref(), content.as_str());
                let usage = reply.usage.expect("usage preserved on content_filter");
                assert_eq!((usage.prompt_tokens, usage.completion_tokens), (12, 4));
            }
        }

        // 3. Empty content with finish_reason == "length" (e.g. reasoning exhausted max_tokens)
        //    is an unparseable max_tokens hit, not a Fatal logprobs error.
        for content in [serde_json::json!(""), serde_json::Value::Null] {
            let (parsed, reply) = run_one(
                serde_json::json!({
                    "choices": [{
                        "message": {"content": content, "reasoning": "still thinking..."},
                        "finish_reason": "length"
                    }]
                }),
                true,
            )
            .await
            .expect("max_tokens exhaustion with empty content must not be Fatal");
            assert!(parsed.category_probs.is_none());
            assert!(parsed.logprob_coverage.is_none());
            assert!(reply.hit_max_tokens);
            assert_eq!(reply.reasoning.as_deref(), Some("still thinking..."));
        }

        // 3b. Empty content with finish_reason == "length" must not parse stray logprobs tokens.
        let (parsed, reply) = run_one(
            serde_json::json!({
                "choices": [{
                    "message": {"content": null, "reasoning": "Verdict: Option 1"},
                    "finish_reason": "length",
                    "logprobs": {
                        "content": [
                            {"token": "Verdict: Option "},
                            {"token": "1", "top_logprobs": [{"token": "1", "logprob": 0.0}]}
                        ]
                    }
                }]
            }),
            true,
        )
        .await
        .unwrap();
        assert!(parsed.category_probs.is_none());
        assert!(reply.hit_max_tokens);

        // 4. Reasoning-only reply that ended normally (finish_reason == "stop") is an
        //    unparseable reply (saved with reasoning, not retried, not Fatal) in both modes.
        for logprobs in [true, false] {
            for content in [serde_json::json!(""), serde_json::Value::Null] {
                let (parsed, reply) = run_one(
                    serde_json::json!({
                        "choices": [{
                            "message": {"content": content, "reasoning": "Verdict: Option 1"},
                            "finish_reason": "stop"
                        }]
                    }),
                    logprobs,
                )
                .await
                .expect("reasoning-only reply must be unparseable, not an error");
                assert!(parsed.category_probs.is_none());
                assert!(parsed.logprob_coverage.is_none());
                assert!(!reply.hit_max_tokens);
                assert_eq!(reply.reasoning.as_deref(), Some("Verdict: Option 1"));
            }
        }
    }

    #[tokio::test]
    async fn test_request_and_200_error_bodies_report_underlying_cause() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        fn test_config(port: u16) -> LlmConfig {
            LlmConfig {
                endpoint: format!("http://127.0.0.1:{port}"),
                model: "mock".to_string(),
                api_key: None,
                temperature: 0.0,
                presence_penalty: None,
                top_p: None,
                logprobs: false,
                max_tokens: 16,
                reasoning_effort: Some("none".to_string()),
                chat_template_kwargs: None,
                provider: None,
                request_timeout: None,
            }
        }

        async fn run_raw_body(body: &str) -> Result<(ParseResult, LlmReply), LlmError> {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let _ = stream.write_all(resp.as_bytes()).await;
            });

            let client = Client::new();
            let result = send_pair_judgement_request(&client, &test_config(port), "prompt", 0.95, true).await;
            server.await.unwrap();
            result
        }

        // 1. Refused connection includes the underlying OS cause (not bare "error sending request").
        let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = closed_listener.local_addr().unwrap().port();
        drop(closed_listener);
        let err = send_pair_judgement_request(&Client::new(), &test_config(closed_port), "prompt", 0.95, true)
            .await
            .err()
            .expect("closed port must fail");
        assert!(
            matches!(err, LlmError::Retryable(ref s) if s.to_ascii_lowercase().contains("connection refused")),
            "expected underlying connection refused cause, got: {err:?}"
        );

        // 2. Provider error inside HTTP 200 (with or without choices) surfaces the error payload.
        for (body, expected) in [
            (r#"{"error":{"message":"Provider returned error","code":502}}"#, "Provider returned error"),
            (r#"{"error":{"message":"Rate limited"},"choices":[]}"#, "Rate limited"),
            (r#"{"error":"upstream down"}"#, "upstream down"),
        ] {
            let err = run_raw_body(body).await.err().expect("200 error payload must fail");
            assert!(
                matches!(err, LlmError::Retryable(ref s) if s.contains("200 response") && s.contains(expected)),
                "body={body}: {err:?}"
            );
        }

        // 2b. Choice-level error (e.g. OpenRouter's `choices[0].error` alongside
        //     `finish_reason: "error"`, with or without `message`, or standalone).
        for (body, expected) in [
            (
                r#"{"choices":[{"message":{"content":"partial"},"finish_reason":"error","error":{"message":"Upstream GPU overloaded","code":503}}]}"#,
                "Upstream GPU overloaded",
            ),
            (
                r#"{"choices":[{"finish_reason":"error","error":"provider crashed"}]}"#,
                "provider crashed",
            ),
            (
                r#"{"choices":[{"message":{"content":"Verdict: Option 1"},"finish_reason":"stop","error":{"message":"stream interrupted"}}]}"#,
                "stream interrupted",
            ),
        ] {
            let err = run_raw_body(body).await.err().expect("choice error payload must fail");
            assert!(
                matches!(err, LlmError::Retryable(ref s) if s.contains(expected)),
                "body={body}: {err:?}"
            );
        }

        // 3. Explicit `"error": null` (top-level and per-choice) on a normal reply still succeeds.
        let (parsed, _) = run_raw_body(
            r#"{"error":null,"choices":[{"error":null,"message":{"content":"Verdict: Option 1"},"finish_reason":"stop"}]}"#,
        )
        .await
        .expect("explicit null error must not fail");
        assert_eq!(parsed.category_probs, Some([1.0, 0.0]));

        // 4. Non-JSON 200 body, empty 200 body, and JSON missing `choices` all report useful context.
        let err = run_raw_body("<html>502 Bad Gateway</html>").await.err().unwrap();
        assert!(
            matches!(err, LlmError::Retryable(ref s) if s.contains("502 Bad Gateway")),
            "{err:?}"
        );

        let err = run_raw_body("").await.err().unwrap();
        assert!(
            matches!(err, LlmError::Retryable(ref s) if s.contains("Empty HTTP 200 response body")),
            "{err:?}"
        );

        let err = run_raw_body(r#"{"status":"ok"}"#).await.err().unwrap();
        assert!(
            matches!(err, LlmError::Retryable(ref s) if s.contains("missing choices") && s.contains("status")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn test_failed_judgement_errors_report_retries_used() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn serve_statuses(statuses: Vec<(u16, &'static str)>) -> (String, tokio::task::JoinHandle<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = tokio::spawn(async move {
                for (code, body) in statuses {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut buf = [0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let resp = format!(
                        "HTTP/1.1 {code} ERR\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            });
            (format!("http://127.0.0.1:{port}"), handle)
        }

        let make_config = |endpoint: String| LlmConfig {
            endpoint,
            model: "test".to_string(),
            api_key: None,
            temperature: 0.0,
            max_tokens: 32,
            logprobs: false,
            reasoning_effort: Some("none".to_string()),
            provider: None,
            top_p: None,
            presence_penalty: None,
            chat_template_kwargs: None,
            request_timeout: None,
        };
        let client = Client::new();

        // 1. Exhausted retries on pair & lineup (max_retries = 1 -> retries_used = 1).
        let (ep1, s1) = serve_statuses(vec![(500, "down"), (500, "still down")]).await;
        let (ep2, s2) = serve_statuses(vec![(500, "down"), (500, "still down")]).await;
        // 2. Retryable error then permanent HTTP 400 (max_retries = 2 -> retries_used = 1).
        let (ep3, s3) = serve_statuses(vec![(500, "transient"), (400, "bad req")]).await;
        let (ep4, s4) = serve_statuses(vec![(500, "transient"), (400, "bad req")]).await;
        // 3. Immediate permanent HTTP 400 on attempt 0 -> retries_used = 0.
        let (ep5, s5) = serve_statuses(vec![(400, "bad req")]).await;

        let c1 = make_config(ep1);
        let c2 = make_config(ep2);
        let c3 = make_config(ep3);
        let c4 = make_config(ep4);
        let c5 = make_config(ep5);

        let (r1, r2, r3, r4, r5) = tokio::join!(
            judge_pair(&client, &c1, "p", "A", "B", 0.95, false, 1, false, "j", &crate::SilentReporter),
            judge_lineup(&client, &c2, "p", 3, 0.95, 1, false, "j", &crate::SilentReporter),
            judge_pair(&client, &c3, "p", "A", "B", 0.95, false, 2, false, "j", &crate::SilentReporter),
            judge_lineup(&client, &c4, "p", 3, 0.95, 2, false, "j", &crate::SilentReporter),
            judge_pair(&client, &c5, "p", "A", "B", 0.95, false, 2, false, "j", &crate::SilentReporter),
        );
        for s in [s1, s2, s3, s4, s5] {
            s.await.unwrap();
        }

        assert!(matches!(r1, Err(JudgementError::Failed { retries_used: 1, .. })));
        assert!(matches!(r2, Err(JudgementError::Failed { retries_used: 1, .. })));
        assert!(matches!(r3, Err(JudgementError::Failed { retries_used: 1, .. })));
        assert!(matches!(r4, Err(JudgementError::Failed { retries_used: 1, .. })));
        assert!(matches!(r5, Err(JudgementError::Failed { retries_used: 0, .. })));
    }
}
