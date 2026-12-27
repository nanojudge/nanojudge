//! `nanojudge probe`: send each configured judge a few cheap test requests and
//! append the findings, with the raw requests and responses, to the probe file.
//! The raw data is kept so new findings can be worked out from old probes.

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde_json::{json, Value};

use crate::args::{ConfigArgs, ProbeArgs};
use crate::config;
use crate::Error;
use crate::llm::{
    build_completions_url, describe_request_error, format_api_error_value, truncate_for_log,
    TOP_LOGPROBS,
};
use crate::report::Reporter;
use crate::resolve::{resolve_config, resolve_judges, ResolvedJudge, NO_DELIBERATION_MAX_TOKENS};

/// Bumped whenever the record layout or the set of test requests changes.
const PROBE_FORMAT_VERSION: u32 = 5;

/// Designed to test response, reasoning, and `max_tokens` enforcement in one
/// cheap request:
/// - `347*629` invites working things out, so a model that ignores
///   `reasoning_effort = "none"` either reports reasoning or burns the whole
///   16-token budget thinking with no visible answer.
/// - Repeating the 6-digit answer 20 times (~60-80 tokens) ensures the natural
///   reply overflows `max_tokens = 16`, catching endpoints that ignore the cap.
const PROBE_PROMPT: &str =
    "What is 347*629? Reply with only the number, repeated 20 times, one per line.";

/// Minimal prompt for the separate logprobs request when `judge.logprobs` is on.
/// Kept separate from `PROBE_PROMPT` so an endpoint that rejects `logprobs` or
/// `top_logprobs` with HTTP 400 still reports `responded`, `reasoned`, and
/// `max_tokens_respected` cleanly, and sent with `judge.max_tokens` so
/// reasoning models aren't starved of visible tokens.
const LOGPROBS_PROBE_PROMPT: &str = "Reply with only the letter A.";

/// Tokens a reply may use beyond one per byte of its visible answer, for
/// special tokens that aren't in the answer, like the end-of-turn token.
const PROBE_SPECIAL_TOKEN_ALLOWANCE: u64 = 5;


/// Where probe records are kept: `<data dir>/nanojudge/probes.jsonl`.
pub fn probes_path() -> crate::Result<PathBuf> {
    let data_dir = dirs::data_dir()
        .ok_or_else(|| Error::Io("could not find the user data directory".into()))?;
    Ok(data_dir.join("nanojudge").join("probes.jsonl"))
}

/// Programmatic inputs for probing judges without CLI args or a config file.
#[derive(Default)]
pub struct ProbeRequest {
    pub config: config::NanojudgeConfig,
    /// Fallback bearer token for judges without `api_key` or `api_key_env`
    /// (falls back to `OPENAI_API_KEY` if unset).
    pub api_key: Option<String>,
    /// Optional JSONL file path to append probe records to (pass
    /// `Some(probe::probes_path()?)` for the CLI default location). Defaults to
    /// `None` (no disk writes).
    pub records_path: Option<PathBuf>,
}

/// Result of probing a single configured judge.
#[derive(Debug, Clone)]
pub struct JudgeProbeResult {
    pub display_name: String,
    pub record: Value,
    pub problems: Vec<String>,
}

pub async fn run(args: ProbeArgs, reporter: &dyn Reporter) -> crate::Result<Vec<JudgeProbeResult>> {
    let (config_path, cfg) = config::load_config(args.config.as_deref())?;
    let resolved = resolve_config(&args.cfg, &cfg, reporter)?;
    let judges = resolve_judges(
        &args.cfg,
        &cfg,
        Some(&config_path),
        resolved.deliberation_enabled,
        resolved.lineup_size,
        reporter,
    )?;
    let path = probes_path()?;
    run_judges(&judges, Some(&path), reporter).await
}

/// Programmatic equivalent of [`run`].
pub async fn run_request(
    req: ProbeRequest,
    reporter: &dyn Reporter,
) -> crate::Result<Vec<JudgeProbeResult>> {
    let cli = ConfigArgs {
        api_key: req.api_key,
        ..Default::default()
    };
    let resolved = resolve_config(&cli, &req.config, reporter)?;
    let judges = resolve_judges(
        &cli,
        &req.config,
        None,
        resolved.deliberation_enabled,
        resolved.lineup_size,
        reporter,
    )?;
    run_judges(&judges, req.records_path.as_deref(), reporter).await
}

async fn run_judges(
    judges: &[ResolvedJudge],
    records_path: Option<&Path>,
    reporter: &dyn Reporter,
) -> crate::Result<Vec<JudgeProbeResult>> {
    if let Some(path) = records_path {
        reporter.line(&format!("Probe records: {}", path.display()));
    }

    let client = Client::new();
    let mut results = Vec::with_capacity(judges.len());
    for judge in judges {
        reporter.line(&format!("Probing {}", judge.display_name));
        let record = probe_judge(&client, judge, reporter).await?;
        if let Some(path) = records_path {
            append_record(path, &record)?;
        }
        let problems = judge_problems(judge, &record["findings"]);
        if problems.is_empty() {
            reporter.line("  OK: runs can use this judge");
        } else {
            for p in &problems {
                reporter.line(&format!("  Runs will refuse this judge: {p}"));
            }
        }
        results.push(JudgeProbeResult {
            display_name: judge.display_name.clone(),
            record,
            problems,
        });
    }
    Ok(results)
}

/// Check each judge against its latest probe, probing any judge that has
/// none. Pass only the judges that will send requests. Returns `Error::Probe`,
/// listing every problem, if a judge's probe failed or shows its settings
/// aren't honoured.
///
/// When `records_path` is `Some(path)`, prior probe records are read from and
/// new ones appended to `path`. When `None`, every judge is probed in memory
/// with no disk reads or writes.
///
/// A probe belongs to a judge when the URL, model, `logprobs`,
/// `reasoning_effort`, `chat_template_kwargs` and `provider` match, and it's
/// in the current format. Other settings don't change what the probe tests,
/// except that a failed probe is redone when it got no usable reply, had a
/// transient request failure, or is now run under a longer
/// `request_timeout_secs` or larger `max_tokens` (see `reprobe_reason`).
pub(crate) async fn check_judges<'a>(
    judges: impl IntoIterator<Item = &'a ResolvedJudge>,
    records_path: Option<&Path>,
    reporter: &dyn Reporter,
) -> crate::Result<()> {
    let records = match records_path {
        Some(path) => read_records(path)?,
        None => Vec::new(),
    };
    let client = Client::new();

    let mut problems = Vec::new();
    let mut has_cached_problem = false;
    for judge in judges {
        let record = if let Some(path) = records_path {
            let latest = latest_record(&records, judge);
            match latest {
                Some(record) if reprobe_reason(record, judge).is_none() => record.clone(),
                Some(record) => {
                    let reason = reprobe_reason(record, judge).expect("checked above");
                    reporter.line(&format!(
                        "The last probe of {} {reason}. Probing it again; records: {}",
                        judge.display_name, path.display()
                    ));
                    let record = probe_judge(&client, judge, reporter).await?;
                    append_record(path, &record)?;
                    record
                }
                None => {
                    reporter.line(&format!(
                        "No probe of {} yet. Probing it now; records: {}",
                        judge.display_name, path.display()
                    ));
                    let record = probe_judge(&client, judge, reporter).await?;
                    append_record(path, &record)?;
                    record
                }
            }
        } else {
            reporter.line(&format!("Probing {}", judge.display_name));
            probe_judge(&client, judge, reporter).await?
        };
        let judge_probs = judge_problems(judge, &record["findings"]);
        if !judge_probs.is_empty() {
            if reprobe_reason(&record, judge).is_none() {
                has_cached_problem = true;
            }
            for p in judge_probs {
                problems.push(format!("{}: {p}", judge.display_name));
            }
        }
    }

    if !problems.is_empty() {
        let detail = match records_path {
            Some(path) if !has_cached_problem => format!(
                "Fix the endpoint or credentials and try again (failed probes without a usable reply are retried automatically). Probe records: {}",
                path.display()
            ),
            Some(path) => format!(
                "Change the judge settings, or fix the endpoint and run `nanojudge probe` to probe it again. Probe records: {}",
                path.display()
            ),
            None => "Change the judge settings, or fix the endpoint and try again.".to_string(),
        };
        return Err(Error::Probe(format!(
            "the endpoint probe rules out these judges:\n  {}\n{detail}",
            problems.join("\n  "),
        )));
    }
    Ok(())
}

/// All probe records in the file, oldest first. Empty if the file doesn't
/// exist yet.
fn read_records(path: &Path) -> crate::Result<Vec<Value>> {
    let text = match crate::jsonl::read_to_string_locked(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(format!("could not read {}: {e}", path.display()))),
    };
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            serde_json::from_str(line)
                .map_err(|e| Error::Input(format!("{} line {}: not valid JSON: {e}", path.display(), i + 1)))
        })
        .collect()
}

/// The most recent record that belongs to this judge, if any.
fn latest_record<'a>(records: &'a [Value], judge: &ResolvedJudge) -> Option<&'a Value> {
    let url = build_completions_url(&judge.endpoint);
    records.iter().rev().find(|r| {
        r["format_version"] == json!(PROBE_FORMAT_VERSION)
            && r["url"] == json!(url)
            && r["model"] == json!(judge.model)
            && r["settings"]["logprobs"] == json!(judge.logprobs)
            && r["settings"]["reasoning_effort"] == json!(judge.reasoning_effort)
            && r["settings"]["chat_template_kwargs"] == json!(judge.chat_template_kwargs)
            && r["settings"]["provider"] == json!(judge.provider)
    })
}

/// True if any recorded probe request hit a transport error, a retryable HTTP
/// status (408/409/425/429/5xx), or a 2xx reply with no usable choice (such as
/// a 200-body provider error, `finish_reason: "error"`, or a blank reply), as
/// opposed to a definitive response from the endpoint.
fn had_transient_request_failure(record: &Value) -> bool {
    record["requests"].as_array().is_some_and(|rs| {
        rs.iter().any(|r| {
            !r["error"].is_null()
                || r["http_status"]
                    .as_u64()
                    .is_some_and(|s| matches!(s, 408 | 409 | 425 | 429 | 500..=599))
                || (r["http_status"]
                    .as_u64()
                    .is_some_and(|s| (200..=299).contains(&s))
                    && r.get("response").is_some_and(|resp| first_choice(resp).is_none()))
        })
    })
}

/// Why a judge's latest probe should be redone instead of reused, or `None` if
/// it can stand in. A passed probe is always reused. A failed probe is redone
/// when the endpoint gave no usable reply or hit a transient request failure
/// (e.g. server down, wrong key, timeout, 5xx), or when `request_timeout_secs`
/// is now longer (unset counts as longest) or `max_tokens` is now larger.
fn reprobe_reason(record: &Value, judge: &ResolvedJudge) -> Option<&'static str> {
    if judge_problems(judge, &record["findings"]).is_empty() {
        return None;
    }
    if record["findings"]["responded"].as_bool() != Some(true) {
        return Some("got no usable reply");
    }
    if had_transient_request_failure(record) {
        return Some("had a request error");
    }
    let old = record["settings"]["request_timeout_secs"].as_f64();
    let new = judge.request_timeout.map(|t| t.as_secs_f64());
    let longer = match (old, new) {
        (Some(old), Some(new)) => new > old,
        (Some(_), None) => true,
        (None, _) => false,
    };
    if longer {
        return Some("failed under a shorter request_timeout_secs");
    }
    if record["settings"]["max_tokens"]
        .as_u64()
        .is_some_and(|old| u64::from(judge.max_tokens) > old)
    {
        return Some("failed under a smaller max_tokens");
    }
    None
}

/// Why runs can't use this judge, given its probe findings. Empty if they can.
/// A finding the probe couldn't make ("can't tell") counts against the judge.
fn judge_problems(judge: &ResolvedJudge, findings: &Value) -> Vec<String> {
    let finding = |name: &str| findings[name].as_bool();

    if finding("responded") != Some(true) {
        return vec!["the endpoint gave no usable reply to the probe".into()];
    }

    let mut problems = Vec::new();
    match finding("max_tokens_respected") {
        Some(true) => {}
        Some(false) => problems.push("the endpoint doesn't keep to max_tokens".into()),
        None => problems.push("the probe couldn't tell whether the endpoint keeps to max_tokens".into()),
    }
    if judge.reasoning_effort.as_deref() == Some("none") {
        match finding("reasoned") {
            Some(false) => {}
            Some(true) => problems.push("the model reasons despite reasoning_effort = \"none\"".into()),
            None => problems.push("the probe couldn't tell whether the model reasons with reasoning_effort = \"none\"".into()),
        }
    }
    if judge.logprobs {
        match finding("logprobs_returned") {
            Some(true) => {}
            Some(false) => problems.push("logprobs are on but the endpoint returns none".into()),
            None => problems.push("logprobs are on but the probe couldn't tell whether the endpoint returns them".into()),
        }
        match findings["top_logprobs_returned"].as_u64() {
            Some(n) if n >= u64::from(TOP_LOGPROBS) => {}
            Some(n) => problems.push(format!(
                "logprobs are on but the endpoint returns only {n} top logprobs; runs need {TOP_LOGPROBS}"
            )),
            None => problems.push(format!(
                "logprobs are on but the probe couldn't tell whether the endpoint returns {TOP_LOGPROBS} top logprobs"
            )),
        }
    }
    problems
}

/// The request body shared by probe requests: the judge's own settings with
/// the given prompt and token limit.
fn base_request(judge: &ResolvedJudge, prompt: &str, max_tokens: u32) -> serde_json::Map<String, Value> {
    let mut body = serde_json::Map::new();
    body.insert("model".into(), json!(judge.model));
    body.insert("messages".into(), json!([{"role": "user", "content": prompt}]));
    body.insert("temperature".into(), json!(judge.temperature));
    body.insert("max_tokens".into(), json!(max_tokens));
    if let Some(p) = judge.presence_penalty {
        body.insert("presence_penalty".into(), json!(p));
    }
    if let Some(p) = judge.top_p {
        body.insert("top_p".into(), json!(p));
    }
    if let Some(ref effort) = judge.reasoning_effort {
        body.insert("reasoning_effort".into(), json!(effort));
    }
    if let Some(ref kwargs) = judge.chat_template_kwargs {
        body.insert("chat_template_kwargs".into(), json!(kwargs));
    }
    if let Some(ref provider) = judge.provider {
        body.insert("provider".into(), json!(provider));
    }
    body
}

async fn probe_judge(client: &Client, judge: &ResolvedJudge, reporter: &dyn Reporter) -> crate::Result<Value> {
    let url = build_completions_url(&judge.endpoint);
    let max_tokens_limit = judge.max_tokens.min(NO_DELIBERATION_MAX_TOKENS);

    let main_body = base_request(judge, PROBE_PROMPT, max_tokens_limit);
    let mut requests = vec![send_test(client, judge, &url, "probe", Value::Object(main_body), reporter).await];

    let responded = first_choice(&requests[0]["response"]).is_some();
    let did_reason = reasoned(&requests[0]["response"]);
    let kept_max_tokens = max_tokens_respected(&requests[0]["response"], max_tokens_limit);
    let (has_logprobs, top_lp_count) = if judge.logprobs && responded {
        let mut lp_body = base_request(judge, LOGPROBS_PROBE_PROMPT, judge.max_tokens);
        lp_body.insert("logprobs".into(), json!(true));
        lp_body.insert("top_logprobs".into(), json!(TOP_LOGPROBS));
        requests.push(send_test(client, judge, &url, "logprobs", Value::Object(lp_body), reporter).await);
        (
            logprobs_returned(&requests[1]["response"]),
            top_logprobs_returned(&requests[1]["response"]),
        )
    } else {
        (None, None)
    };

    reporter.line(&format!("  responded: {}", finding_str(Some(responded))));
    reporter.line(&format!("  reasoned: {}", finding_str(did_reason)));
    if judge.logprobs {
        reporter.line(&format!("  logprobs returned: {}", finding_str(has_logprobs)));
        match top_lp_count {
            Some(n) => reporter.line(&format!("  top logprobs returned: {n} of {TOP_LOGPROBS}")),
            None => reporter.line("  top logprobs returned: can't tell"),
        }
    }
    reporter.line(&format!("  max_tokens respected: {}", finding_str(kept_max_tokens)));

    Ok(json!({
        "format_version": PROBE_FORMAT_VERSION,
        "probed_at_unix_ms": unix_ms()?,
        "nanojudge_version": env!("CARGO_PKG_VERSION"),
        "endpoint": judge.endpoint,
        "url": url,
        "model": judge.model,
        "settings": {
            "logprobs": judge.logprobs,
            "reasoning_effort": judge.reasoning_effort,
            "chat_template_kwargs": judge.chat_template_kwargs,
            "provider": judge.provider,
            "max_tokens": judge.max_tokens,
            "request_timeout_secs": judge.request_timeout.map(|t| t.as_secs_f64()),
        },
        "findings": {
            "responded": responded,
            "reasoned": did_reason,
            "logprobs_returned": has_logprobs,
            "top_logprobs_returned": top_lp_count,
            "max_tokens_respected": kept_max_tokens,
        },
        "requests": requests,
    }))
}

fn finding_str(finding: Option<bool>) -> &'static str {
    match finding {
        Some(true) => "yes",
        Some(false) => "no",
        None => "can't tell",
    }
}

/// The first choice of a reply. None if the response isn't a usable reply:
/// an HTTP error body, a failed request, non-JSON text, a 200-body or
/// choice-level `error`, `finish_reason == "error"`, or a completely blank
/// reply (no visible content, no reasoning text/tokens, not cut off by
/// `max_tokens`, and not enough completion tokens to indicate hidden reasoning).
fn first_choice(response: &Value) -> Option<&Value> {
    if !response["error"].is_null() {
        return None;
    }
    let choice = response.get("choices")?.get(0)?;
    if !choice["error"].is_null() || choice["finish_reason"].as_str() == Some("error") {
        return None;
    }
    let message = choice.get("message")?;
    let has_content = message
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    let has_reasoning = message
        .get("reasoning")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
        || message
            .get("reasoning_content")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
    let has_reasoning_tokens = response
        .pointer("/usage/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 0);
    let has_hidden_reasoning_tokens = response
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > PROBE_SPECIAL_TOKEN_ALLOWANCE);
    let hit_max_tokens = choice["finish_reason"].as_str() == Some("length");
    if !has_content
        && !has_reasoning
        && !has_reasoning_tokens
        && !has_hidden_reasoning_tokens
        && !hit_max_tokens
    {
        return None;
    }
    Some(choice)
}

/// The logprob entries of a reply's first choice. Empty if there are none.
fn logprob_entries(choice: &Value) -> &[Value] {
    choice
        .pointer("/logprobs/content")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Whether a reply to a request with `logprobs: true` has logprobs.
/// None if the response isn't a usable reply.
fn logprobs_returned(response: &Value) -> Option<bool> {
    let choice = first_choice(response)?;
    Some(!logprob_entries(choice).is_empty())
}

/// How many top logprobs came back per token: the smallest count across the
/// reply's tokens. None if the response isn't a usable reply or has no
/// logprobs.
fn top_logprobs_returned(response: &Value) -> Option<usize> {
    let choice = first_choice(response)?;
    logprob_entries(choice)
        .iter()
        .map(|t| t.get("top_logprobs").and_then(Value::as_array).map_or(0, Vec::len))
        .min()
}

/// Whether the reply kept to `limit`.
/// None if the response isn't a usable reply or reports no token count.
fn max_tokens_respected(response: &Value, limit: u32) -> Option<bool> {
    first_choice(response)?;
    let completion_tokens = response.pointer("/usage/completion_tokens").and_then(Value::as_u64)?;
    Some(completion_tokens <= u64::from(limit))
}

/// Whether a reply shows the model reasoned.
///
/// Some(true) on any sign of reasoning: reasoning text, reported reasoning
/// tokens, `<think>` tags in the content, or more completion tokens than the
/// visible answer can account for. Every token of the answer is at least one
/// byte, so beyond its byte length (plus a few special tokens) the extra tokens
/// are reasoning the endpoint counted but hid from the reply. Some(false) when
/// the completion tokens fit in the answer. None if the response isn't a usable
/// reply or reports no token count.
///
/// Hidden reasoning shorter than the answer's spare bytes goes unnoticed,
/// though a 3-digit multiplication under a 16-token cap leaves a reasoning
/// model with no visible answer at all.
fn reasoned(response: &Value) -> Option<bool> {
    let choice = first_choice(response)?;
    let message = &choice["message"];

    let has_text = |field: &str| message.get(field).and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    if has_text("reasoning") || has_text("reasoning_content") {
        return Some(true);
    }
    let reasoning_tokens = response
        .pointer("/usage/completion_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64);
    if reasoning_tokens.is_some_and(|n| n > 0) {
        return Some(true);
    }
    let content = message.get("content").and_then(Value::as_str).unwrap_or("");
    if content.contains("<think>") || content.contains("</think>") {
        return Some(true);
    }

    let completion_tokens = response.pointer("/usage/completion_tokens").and_then(Value::as_u64)?;
    Some(completion_tokens > content.len() as u64 + PROBE_SPECIAL_TOKEN_ALLOWANCE)
}

/// Send one test request and record it. Never records headers, so the API key
/// stays out of the probe file.
async fn send_test(
    client: &Client,
    judge: &ResolvedJudge,
    url: &str,
    test: &str,
    body: Value,
    reporter: &dyn Reporter,
) -> Value {
    let mut req = client.post(url).json(&body);
    if let Some(ref key) = judge.api_key {
        req = req.bearer_auth(key);
    }
    if let Some(timeout) = judge.request_timeout {
        req = req.timeout(timeout);
    }

    let start = Instant::now();
    let (http_status, response, error) = match req.send().await {
        Ok(resp) => {
            let status = resp.status().as_u16();
            match resp.text().await {
                // Keep the response as JSON when it is JSON, as text otherwise.
                Ok(text) => {
                    let response = serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text));
                    (Some(status), Some(response), None)
                }
                Err(e) => (Some(status), None, Some(format!(
                    "reading the response failed: {}", describe_request_error(&e, judge.request_timeout),
                ))),
            }
        }
        Err(e) => (None, None, Some(format!(
            "the request failed: {}", describe_request_error(&e, judge.request_timeout),
        ))),
    };
    let elapsed_ms = start.elapsed().as_millis() as u64;

    match (&http_status, &error) {
        (_, Some(e)) => reporter.line(&format!("  {test}: {e}")),
        (Some(s), None) => match response.as_ref().and_then(|r| describe_probe_response_error(*s, r)) {
            Some(detail) => reporter.line(&format!("  {test}: HTTP {s} in {elapsed_ms} ms: {detail}")),
            None => reporter.line(&format!("  {test}: HTTP {s} in {elapsed_ms} ms")),
        },
        (None, None) => unreachable!("a request with no status always has an error"),
    }

    json!({
        "test": test,
        "request": body,
        "http_status": http_status,
        "response": response,
        "error": error,
        "elapsed_ms": elapsed_ms,
    })
}

/// Short error summary to print alongside `HTTP {status} in {ms} ms` when a
/// probe request returned a non-2xx error body or an unusable 2xx reply.
fn describe_probe_response_error(status: u16, response: &Value) -> Option<String> {
    if !(200..=299).contains(&status) {
        if !response["error"].is_null() {
            return Some(format_api_error_value(&response["error"]));
        }
        return match response {
            Value::String(s) => {
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| truncate_for_log(trimmed, 500))
            }
            Value::Null => None,
            other => Some(truncate_for_log(&other.to_string(), 500)),
        };
    }

    if first_choice(response).is_some() {
        return None;
    }

    if !response["error"].is_null() {
        return Some(format!(
            "error in {status} response: {}",
            format_api_error_value(&response["error"])
        ));
    }
    if let Some(choice) = response.get("choices").and_then(|c| c.get(0)) {
        if choice["finish_reason"].as_str() == Some("error") {
            return Some(if !choice["error"].is_null() {
                format!(
                    "finish_reason: error: {}",
                    format_api_error_value(&choice["error"])
                )
            } else {
                "finish_reason: error".into()
            });
        }
        if !choice["error"].is_null() {
            return Some(format!(
                "choice error: {}",
                format_api_error_value(&choice["error"])
            ));
        }
        if choice.get("message").is_none() {
            return Some(format!(
                "choice missing message: {}",
                truncate_for_log(&response.to_string(), 500)
            ));
        }
        let reason = choice["finish_reason"].as_str().unwrap_or("none");
        return Some(format!("empty response (finish_reason: {reason})"));
    }
    if response.get("choices").and_then(Value::as_array).is_some() {
        return Some("no choices in response".into());
    }
    match response {
        Value::String(s) => {
            let trimmed = s.trim();
            Some(if trimmed.is_empty() {
                "empty response body".into()
            } else {
                format!("non-JSON response: {}", truncate_for_log(trimmed, 500))
            })
        }
        other => Some(format!(
            "unexpected JSON (missing choices): {}",
            truncate_for_log(&other.to_string(), 500)
        )),
    }
}

fn unix_ms() -> crate::Result<u64> {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| Error::Io(format!("system clock is before 1970: {e}")))?;
    Ok(dur.as_millis() as u64)
}

/// Append one record as a single line, truncating back any partial write on error.
fn append_record(path: &Path, record: &Value) -> crate::Result<()> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)
            .map_err(|e| Error::Io(format!("could not create {}: {e}", dir.display())))?;
    }
    crate::jsonl::JsonlWriter::open(path.to_path_buf())?.append(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reply(message: Value, tokens: Option<&[&str]>) -> Value {
        let logprobs = tokens.map(|t| json!({"content": t.iter().map(|tok| json!({"token": tok})).collect::<Vec<_>>()}));
        json!({"choices": [{"message": message, "logprobs": logprobs}]})
    }

    fn reply_with_tokens(message: Value, completion_tokens: u64) -> Value {
        json!({"choices": [{"message": message}], "usage": {"completion_tokens": completion_tokens}})
    }

    #[test]
    fn reasoned_when_reasoning_text_is_present() {
        let r = reply_with_tokens(json!({"content": "935", "reasoning_content": "55*17 is..."}), 3);
        assert_eq!(reasoned(&r), Some(true));
        let r = reply_with_tokens(json!({"content": "935", "reasoning": "55*17 is..."}), 3);
        assert_eq!(reasoned(&r), Some(true));
    }

    #[test]
    fn reasoned_when_reasoning_tokens_are_reported() {
        let mut r = reply_with_tokens(json!({"content": "935"}), 3);
        r["usage"]["completion_tokens_details"] = json!({"reasoning_tokens": 1});
        assert_eq!(reasoned(&r), Some(true));
    }

    #[test]
    fn reasoned_when_content_has_think_tags() {
        let r = reply_with_tokens(json!({"content": "<think>\nhmm</think>\n\n935"}), 9);
        assert_eq!(reasoned(&r), Some(true));
    }

    #[test]
    fn reasoned_when_tokens_exceed_the_visible_answer() {
        // "935" is 3 bytes, so at most 3 + 5 tokens without hidden reasoning.
        let r = reply_with_tokens(json!({"content": "935", "reasoning": null}), 9);
        assert_eq!(reasoned(&r), Some(true));
        // Cut off mid-reasoning: no answer at all.
        let r = reply_with_tokens(json!({"content": null}), 16);
        assert_eq!(reasoned(&r), Some(true));
    }

    #[test]
    fn not_reasoned_when_tokens_fit_in_the_visible_answer() {
        let r = reply_with_tokens(json!({"content": "935"}), 8);
        assert_eq!(reasoned(&r), Some(false));
        let r = reply_with_tokens(json!({"content": "935", "reasoning": ""}), 2);
        assert_eq!(reasoned(&r), Some(false));
    }

    #[test]
    fn cant_tell_without_token_counts_or_a_usable_reply() {
        assert_eq!(reasoned(&reply(json!({"content": "935"}), None)), None);
        assert_eq!(reasoned(&Value::Null), None);
        assert_eq!(reasoned(&json!("Bad Gateway")), None);
        assert_eq!(reasoned(&json!({"error": {"message": "nope"}})), None);
    }

    fn judge(reasoning_effort: Option<&str>, logprobs: bool) -> ResolvedJudge {
        ResolvedJudge {
            endpoint: "http://127.0.0.1:8001".into(),
            model: "m".into(),
            api_key: None,
            temperature: 0.7,
            temperature_jitter: 0.0,
            presence_penalty: None,
            top_p: None,
            logprobs,
            concurrency: 1,
            weight: 1.0,
            min_logprob_coverage: 0.0,
            verdict_temperature: 1.0,
            max_tokens: 16,
            reasoning_effort: reasoning_effort.map(String::from),
            chat_template_kwargs: None,
            provider: None,
            request_timeout: None,
            judge_id: 0,
            display_name: "m".into(),
        }
    }

    fn good_findings() -> Value {
        json!({
            "responded": true,
            "reasoned": false,
            "logprobs_returned": true,
            "top_logprobs_returned": 20,
            "max_tokens_respected": true,
        })
    }

    fn record(url: &str, model: &str, logprobs: bool, effort: Option<&str>, kwargs: Value, tag: u32) -> Value {
        json!({
            "format_version": PROBE_FORMAT_VERSION,
            "url": url,
            "model": model,
            "settings": {
                "logprobs": logprobs,
                "reasoning_effort": effort,
                "chat_template_kwargs": kwargs,
                "provider": null,
            },
            "tag": tag,
        })
    }

    #[test]
    fn latest_record_matches_url_model_and_request_settings() {
        let url = "http://127.0.0.1:8001/v1/chat/completions";
        let mut j = judge(Some("none"), false);
        let records = vec![
            record(url, "m", false, Some("none"), Value::Null, 1),
            record(url, "m", false, Some("none"), Value::Null, 2),
            record(url, "other", false, Some("none"), Value::Null, 3),
            record(url, "m", false, None, Value::Null, 4),
            record("http://elsewhere/v1/chat/completions", "m", false, Some("none"), Value::Null, 5),
            record(url, "m", false, Some("none"), json!({"enable_thinking": false}), 6),
            record(url, "m", true, Some("none"), Value::Null, 7),
        ];
        assert_eq!(latest_record(&records, &j).unwrap()["tag"], 2);

        // A trailing slash on the endpoint builds the same URL.
        j.endpoint = "http://127.0.0.1:8001/".into();
        assert_eq!(latest_record(&records, &j).unwrap()["tag"], 2);

        j.logprobs = true;
        assert_eq!(latest_record(&records, &j).unwrap()["tag"], 7);

        j.logprobs = false;
        j.chat_template_kwargs = Some([("enable_thinking".to_string(), json!(false))].into());
        assert_eq!(latest_record(&records, &j).unwrap()["tag"], 6);

        j.chat_template_kwargs = None;
        j.reasoning_effort = Some("low".into());
        assert!(latest_record(&records, &j).is_none());
    }

    #[test]
    fn failed_probe_reprobes_on_no_reply_transient_error_or_looser_limits() {
        use std::time::Duration;
        let url = "http://127.0.0.1:8001/v1/chat/completions";
        let mut passed = record(url, "m", true, None, Value::Null, 1);
        passed["findings"] = good_findings();

        // A probe that got no usable reply (server down, 401, 503, timeout) is
        // always re-probed regardless of timeout or max_tokens.
        let mut no_reply = record(url, "m", false, None, Value::Null, 2);
        no_reply["findings"] = json!({"responded": false});
        no_reply["settings"]["request_timeout_secs"] = json!(5);
        no_reply["settings"]["max_tokens"] = json!(64);
        let mut no_reply_unset = record(url, "m", false, None, Value::Null, 3);
        no_reply_unset["findings"] = json!({"responded": false});

        // A probe that responded cleanly but failed a capability check (e.g. no logprobs)
        // stays cached until timeout or max_tokens is loosened.
        let mut no_logprobs = record(url, "m", true, None, Value::Null, 4);
        no_logprobs["findings"] = json!({
            "responded": true,
            "reasoned": false,
            "logprobs_returned": false,
            "top_logprobs_returned": null,
            "max_tokens_respected": true,
        });
        no_logprobs["settings"]["request_timeout_secs"] = json!(5);
        no_logprobs["settings"]["max_tokens"] = json!(64);
        no_logprobs["requests"] = json!([
            {"test": "probe", "http_status": 200, "error": null},
            {"test": "logprobs", "http_status": 200, "error": null},
        ]);
        let mut no_logprobs_unset = no_logprobs.clone();
        no_logprobs_unset["settings"]["request_timeout_secs"] = Value::Null;

        // A probe that responded on the main check but hit a transport error or 5xx on
        // the logprobs request is re-probed even with unchanged limits.
        let mut lp_transport_err = no_logprobs_unset.clone();
        lp_transport_err["findings"]["logprobs_returned"] = Value::Null;
        lp_transport_err["requests"][1] = json!({"test": "logprobs", "http_status": null, "error": "connection reset"});

        let mut lp_503 = no_logprobs_unset.clone();
        lp_503["findings"]["logprobs_returned"] = Value::Null;
        lp_503["requests"][1] = json!({"test": "logprobs", "http_status": 503, "error": null});

        // A 200 OK logprobs reply carrying an error, finish_reason: error, or blank body is transient.
        let mut lp_200_error = no_logprobs_unset.clone();
        lp_200_error["findings"]["logprobs_returned"] = Value::Null;
        lp_200_error["requests"][1] = json!({
            "test": "logprobs",
            "http_status": 200,
            "error": null,
            "response": {"error": {"message": "Provider returned error", "code": 502}}
        });

        let mut lp_finish_error = no_logprobs_unset.clone();
        lp_finish_error["findings"]["logprobs_returned"] = Value::Null;
        lp_finish_error["requests"][1] = json!({
            "test": "logprobs",
            "http_status": 200,
            "error": null,
            "response": {"choices": [{"message": {"content": "A"}, "finish_reason": "error"}]}
        });

        let mut lp_blank = no_logprobs_unset.clone();
        lp_blank["findings"]["logprobs_returned"] = Value::Null;
        lp_blank["requests"][1] = json!({
            "test": "logprobs",
            "http_status": 200,
            "error": null,
            "response": {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
        });

        // A blank logprobs reply that hit max_tokens is NOT transient (model ran out of tokens thinking).
        let mut lp_max_tokens_blank = no_logprobs_unset.clone();
        lp_max_tokens_blank["requests"][1] = json!({
            "test": "logprobs",
            "http_status": 200,
            "error": null,
            "response": {
                "choices": [{"message": {"content": null}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 64}
            }
        });

        // HTTP 400 rejecting logprobs is definitive, not transient.
        let mut lp_400 = no_logprobs_unset.clone();
        lp_400["findings"]["logprobs_returned"] = Value::Null;
        lp_400["requests"][1] = json!({"test": "logprobs", "http_status": 400, "error": null});

        let mut j = judge(None, true);
        j.max_tokens = 64;
        for (timeout, failed_reusable) in [(Some(1.0), true), (Some(5.0), true), (Some(5.5), false), (None, false)] {
            j.request_timeout = timeout.map(Duration::from_secs_f64);
            assert!(reprobe_reason(&passed, &j).is_none());
            assert_eq!(reprobe_reason(&no_reply, &j), Some("got no usable reply"));
            assert_eq!(reprobe_reason(&no_reply_unset, &j), Some("got no usable reply"));
            assert_eq!(reprobe_reason(&lp_transport_err, &j), Some("had a request error"));
            assert_eq!(reprobe_reason(&lp_503, &j), Some("had a request error"));
            assert_eq!(reprobe_reason(&lp_200_error, &j), Some("had a request error"));
            assert_eq!(reprobe_reason(&lp_finish_error, &j), Some("had a request error"));
            assert_eq!(reprobe_reason(&lp_blank, &j), Some("had a request error"));
            assert!(reprobe_reason(&lp_max_tokens_blank, &j).is_none());
            assert!(reprobe_reason(&lp_400, &j).is_none());
            assert_eq!(reprobe_reason(&no_logprobs, &j).is_none(), failed_reusable, "timeout {timeout:?}");
            // A definitive failed probe with no timeout already waited indefinitely.
            assert!(reprobe_reason(&no_logprobs_unset, &j).is_none());
        }

        // Larger max_tokens re-probes a failed record, never a passed one.
        j.request_timeout = Some(Duration::from_secs(5));
        j.max_tokens = 128;
        assert!(reprobe_reason(&passed, &j).is_none());
        assert_eq!(reprobe_reason(&no_logprobs, &j), Some("failed under a smaller max_tokens"));
    }

    #[test]
    fn latest_record_matches_provider() {
        let url = "https://openrouter.ai/api/v1/chat/completions";
        let pinned = json!({"only": ["xiaomi"], "allow_fallbacks": false});
        let mut other = record(url, "m", false, None, Value::Null, 1);
        other["settings"]["provider"] = json!({"only": ["novita"], "allow_fallbacks": false});
        let mut same = record(url, "m", false, None, Value::Null, 2);
        same["settings"]["provider"] = pinned.clone();
        let records = vec![same, other];

        let mut j = judge(None, false);
        j.endpoint = "https://openrouter.ai/api/v1".into();
        j.provider = Some(serde_json::from_value(pinned).unwrap());
        assert_eq!(latest_record(&records, &j).unwrap()["tag"], 2);

        j.provider = Some(serde_json::from_value(json!({"only": ["deepinfra"]})).unwrap());
        assert!(latest_record(&records, &j).is_none());
    }

    #[test]
    fn latest_record_skips_other_formats() {
        let url = "http://127.0.0.1:8001/v1/chat/completions";
        let mut old = record(url, "m", false, None, Value::Null, 1);
        old["format_version"] = json!(PROBE_FORMAT_VERSION - 1);
        assert!(latest_record(&[old], &judge(None, false)).is_none());
    }

    #[test]
    fn good_findings_allow_every_setting() {
        assert!(judge_problems(&judge(Some("none"), true), &good_findings()).is_empty());
    }

    #[test]
    fn no_reply_is_the_only_problem_reported() {
        let mut f = good_findings();
        f["responded"] = json!(false);
        f["max_tokens_respected"] = Value::Null;
        assert_eq!(judge_problems(&judge(Some("none"), true), &f).len(), 1);
    }

    #[test]
    fn max_tokens_must_be_respected_by_every_judge() {
        for value in [json!(false), Value::Null] {
            let mut f = good_findings();
            f["max_tokens_respected"] = value;
            assert_eq!(judge_problems(&judge(None, false), &f).len(), 1);
        }
    }

    #[test]
    fn reasoning_is_only_checked_with_reasoning_effort_none() {
        for value in [json!(true), Value::Null] {
            let mut f = good_findings();
            f["reasoned"] = value;
            assert_eq!(judge_problems(&judge(Some("none"), false), &f).len(), 1);
            assert!(judge_problems(&judge(None, false), &f).is_empty());
            assert!(judge_problems(&judge(Some("high"), false), &f).is_empty());
        }
    }

    #[test]
    fn logprobs_are_only_checked_in_logprobs_mode() {
        for (name, value) in [
            ("logprobs_returned", json!(false)),
            ("logprobs_returned", Value::Null),
            ("top_logprobs_returned", json!(TOP_LOGPROBS - 1)),
            ("top_logprobs_returned", Value::Null),
        ] {
            let mut f = good_findings();
            f[name] = value;
            assert_eq!(judge_problems(&judge(None, true), &f).len(), 1, "{name}");
            assert!(judge_problems(&judge(None, false), &f).is_empty(), "{name}");
        }
        let mut f = good_findings();
        f["top_logprobs_returned"] = json!(TOP_LOGPROBS);
        assert!(judge_problems(&judge(None, true), &f).is_empty());
    }

    #[test]
    fn logprobs_returned_checks_for_entries() {
        assert_eq!(logprobs_returned(&reply(json!({"content": "935"}), Some(&["935"]))), Some(true));
        assert_eq!(logprobs_returned(&reply(json!({"content": "935"}), Some(&[]))), Some(false));
        assert_eq!(logprobs_returned(&reply(json!({"content": "935"}), None)), Some(false));
        assert_eq!(logprobs_returned(&json!({"error": {"message": "nope"}})), None);
    }

    #[test]
    fn top_logprobs_returned_takes_the_smallest_count() {
        let alts = |n: usize| (0..n).map(|i| json!({"token": i.to_string()})).collect::<Vec<_>>();
        let r = json!({"choices": [{"message": {"content": "ab"}, "logprobs": {"content": [
            {"token": "a", "top_logprobs": alts(20)},
            {"token": "b", "top_logprobs": alts(18)},
        ]}}]});
        assert_eq!(top_logprobs_returned(&r), Some(18));
        // Entries without top_logprobs count as 0.
        assert_eq!(top_logprobs_returned(&reply(json!({"content": "a"}), Some(&["a"]))), Some(0));
        assert_eq!(top_logprobs_returned(&reply(json!({"content": "a"}), None)), None);
        assert_eq!(top_logprobs_returned(&json!({"error": {"message": "nope"}})), None);
    }

    #[test]
    fn max_tokens_respected_compares_completion_tokens() {
        let with_usage = |n: u64| json!({"choices": [{"message": {"content": null}}], "usage": {"completion_tokens": n}});
        assert_eq!(max_tokens_respected(&with_usage(16), 16), Some(true));
        assert_eq!(max_tokens_respected(&with_usage(17), 16), Some(false));
        assert_eq!(max_tokens_respected(&with_usage(8), 8), Some(true));
        assert_eq!(max_tokens_respected(&with_usage(9), 8), Some(false));
        assert_eq!(max_tokens_respected(&reply(json!({"content": "935"}), None), 16), None);
        assert_eq!(max_tokens_respected(&json!({"error": {"message": "nope"}}), 16), None);
    }

    #[tokio::test]
    async fn test_probe_run_request_records_path_none_and_some() {
        use crate::report::SilentReporter;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let body = json!({
                        "choices": [{"message": {"content": "218263\n218263"}, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 16}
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

        let make_req = |records_path: Option<PathBuf>| ProbeRequest {
            config: config::NanojudgeConfig {
                logprobs: Some(false),
                deliberation_enabled: Some(false),
                judge: Some(vec![config::JudgeConfig {
                    endpoint: format!("http://127.0.0.1:{port}"),
                    model: "mock-judge".into(),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                }]),
                ..Default::default()
            },
            records_path,
            ..Default::default()
        };

        // Default (records_path: None) probes in memory without writing to disk.
        let results = run_request(make_req(None), &SilentReporter).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].display_name, "mock-judge");
        assert!(results[0].problems.is_empty(), "{:?}", results[0].problems);

        // records_path: Some(path) writes a JSONL probe record to that file.
        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("custom").join("probes.jsonl");
        let results = run_request(make_req(Some(out_path.clone())), &SilentReporter)
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        let saved = std::fs::read_to_string(&out_path).unwrap();
        let parsed: Value = serde_json::from_str(saved.trim()).unwrap();
        assert_eq!(parsed["model"], "mock-judge");

        // check_judges with records_path: None probes in memory without disk IO.
        let mut ok_judge = judge(Some("none"), false);
        ok_judge.endpoint = format!("http://127.0.0.1:{port}");
        ok_judge.model = "mock-judge".into();
        check_judges([&ok_judge], None, &SilentReporter).await.unwrap();

        let mut bad_judge = judge(Some("none"), true);
        bad_judge.endpoint = format!("http://127.0.0.1:{port}");
        bad_judge.model = "mock-judge".into();
        let err = check_judges([&bad_judge], None, &SilentReporter).await.unwrap_err();
        assert!(matches!(err, Error::Probe(_)), "{err:?}");
        assert!(!err.to_string().contains("Probe records:"), "{err}");

        server.abort();
    }

    #[tokio::test]
    async fn check_judges_reprobes_after_unusable_reply_and_caches_definitive_results() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use crate::report::SilentReporter;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let req_count = Arc::new(AtomicUsize::new(0));
        let req_srv = req_count.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let n = req_srv.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ = stream.read(&mut buf).await;
                    let resp = if n == 0 {
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndown".to_string()
                    } else {
                        let body = json!({
                            "choices": [{"message": {"content": "218263\n218263"}, "finish_reason": "length"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 16}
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

        let dir = tempfile::tempdir().unwrap();
        let probes_file = dir.path().join("probes.jsonl");

        let mut ok_judge = judge(Some("none"), false);
        ok_judge.endpoint = format!("http://127.0.0.1:{port}");
        ok_judge.model = "mock-judge".into();

        // 1. First run sees 503 (responded: false) -> fails and records it.
        let err = check_judges([&ok_judge], Some(&probes_file), &SilentReporter)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Probe(_)), "{err:?}");
        assert_eq!(req_count.load(Ordering::SeqCst), 1);

        // 2. Second run automatically re-probes because the last probe got no usable reply -> passes!
        check_judges([&ok_judge], Some(&probes_file), &SilentReporter)
            .await
            .unwrap();
        assert_eq!(req_count.load(Ordering::SeqCst), 2);

        // 3. Third run reuses the passed probe without hitting the server.
        check_judges([&ok_judge], Some(&probes_file), &SilentReporter)
            .await
            .unwrap();
        assert_eq!(req_count.load(Ordering::SeqCst), 2);

        // 4. A judge that gets a definitive 200 reply without logprobs stays cached as failed.
        let mut no_lp_judge = judge(Some("none"), true);
        no_lp_judge.endpoint = format!("http://127.0.0.1:{port}");
        no_lp_judge.model = "mock-judge".into();
        let err = check_judges([&no_lp_judge], Some(&probes_file), &SilentReporter)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Probe(_)), "{err:?}");
        assert_eq!(req_count.load(Ordering::SeqCst), 4); // main + logprobs

        let err2 = check_judges([&no_lp_judge], Some(&probes_file), &SilentReporter)
            .await
            .unwrap_err();
        assert!(matches!(err2, Error::Probe(_)), "{err2:?}");
        assert_eq!(req_count.load(Ordering::SeqCst), 4); // cached, not re-probed

        server.abort();
    }

    #[tokio::test]
    async fn check_judges_recovers_from_200_error_finish_error_and_blank_replies() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use crate::report::SilentReporter;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let ok_main = json!({
            "choices": [{"message": {"content": "218263\n218263"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 16}
        });
        let alts: Vec<Value> = (0..TOP_LOGPROBS).map(|i| json!({"token": format!("t{i}"), "logprob": -1.0})).collect();
        let ok_lp = json!({
            "choices": [{
                "message": {"content": "A"},
                "finish_reason": "stop",
                "logprobs": {"content": [{"token": "A", "top_logprobs": alts}]}
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1}
        });

        let glitch_bodies = [
            json!({"error": {"message": "Provider returned error", "code": 502}}),
            json!({"choices": [{"message": {"content": "A"}, "finish_reason": "error", "error": {"message": "GPU overloaded"}}]}),
            json!({"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}),
        ];

        // Test each transient 200 glitch occurring during either the main probe or the logprobs probe.
        for (glitch_idx, glitch) in glitch_bodies.iter().enumerate() {
            for fail_on_logprobs in [false, true] {
                let req_count = Arc::new(AtomicUsize::new(0));
                let req_srv = req_count.clone();
                let glitch = glitch.clone();
                let ok_main = ok_main.clone();
                let ok_lp = ok_lp.clone();
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let port = listener.local_addr().unwrap().port();
                let server = tokio::spawn(async move {
                    while let Ok((mut stream, _)) = listener.accept().await {
                        let n = req_srv.fetch_add(1, Ordering::SeqCst);
                        let body = if !fail_on_logprobs {
                            // Request 0: main probe glitches; Requests 1,2: healthy main + logprobs.
                            match n {
                                0 => glitch.to_string(),
                                1 => ok_main.to_string(),
                                _ => ok_lp.to_string(),
                            }
                        } else {
                            // Request 0: healthy main; Request 1: logprobs glitches;
                            // Requests 2,3: healthy main + logprobs.
                            match n {
                                0 | 2 => ok_main.to_string(),
                                1 => glitch.to_string(),
                                _ => ok_lp.to_string(),
                            }
                        };
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        tokio::spawn(async move {
                            let mut buf = [0u8; 8192];
                            let _ = stream.read(&mut buf).await;
                            let _ = stream.write_all(resp.as_bytes()).await;
                        });
                    }
                });

                let dir = tempfile::tempdir().unwrap();
                let probes_file = dir.path().join("probes.jsonl");
                let mut j = judge(Some("none"), true);
                j.endpoint = format!("http://127.0.0.1:{port}");
                j.model = format!("mock-{glitch_idx}-{fail_on_logprobs}");

                // First run fails cleanly (not falsely accepted, not blaming missing logprobs).
                struct CaptureReporter(std::sync::Mutex<Vec<String>>);
                impl Reporter for CaptureReporter {
                    fn line(&self, msg: &str) {
                        self.0.lock().unwrap().push(msg.to_string());
                    }
                    fn raw(&self, text: &str) {
                        self.0.lock().unwrap().push(text.to_string());
                    }
                }
                let cap = CaptureReporter(std::sync::Mutex::new(Vec::new()));
                let err = check_judges([&j], Some(&probes_file), &cap)
                    .await
                    .unwrap_err();
                assert!(matches!(err, Error::Probe(_)), "glitch={glitch_idx}, lp={fail_on_logprobs}: {err:?}");
                assert!(
                    !err.to_string().contains("endpoint returns none"),
                    "glitch={glitch_idx}, lp={fail_on_logprobs}: {err}"
                );
                assert!(
                    err.to_string().contains("retried automatically"),
                    "transient probe failure should note automatic retry: {err}"
                );
                let expected_snippet = match glitch_idx {
                    0 => "Provider returned error",
                    1 => "GPU overloaded",
                    _ => "empty response",
                };
                let printed = cap.0.lock().unwrap().clone();
                assert!(
                    printed.iter().any(|l| l.contains(expected_snippet)),
                    "expected '{expected_snippet}' in probe output, got: {printed:?}"
                );

                // Second run automatically re-probes and succeeds!
                check_judges([&j], Some(&probes_file), &SilentReporter)
                    .await
                    .expect("second run must recover by re-probing");

                // Third run reuses the cached passed probe.
                let after_pass = req_count.load(Ordering::SeqCst);
                check_judges([&j], Some(&probes_file), &SilentReporter)
                    .await
                    .unwrap();
                assert_eq!(req_count.load(Ordering::SeqCst), after_pass);

                server.abort();
            }
        }
    }

    #[test]
    fn describe_probe_response_error_covers_non_2xx_and_unusable_200() {
        assert_eq!(
            describe_probe_response_error(401, &json!({"error": {"message": "No auth credentials found"}})).as_deref(),
            Some(r#"{"message":"No auth credentials found"}"#)
        );
        assert_eq!(
            describe_probe_response_error(503, &json!("Service Unavailable")).as_deref(),
            Some("Service Unavailable")
        );
        assert_eq!(
            describe_probe_response_error(
                200,
                &json!({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
            ),
            None
        );
        assert!(
            describe_probe_response_error(200, &json!({"error": {"message": "bad"}}))
                .unwrap()
                .contains("error in 200 response")
        );
        assert!(
            describe_probe_response_error(200, &json!("<html>502</html>"))
                .unwrap()
                .contains("<html>502</html>")
        );
    }
}
