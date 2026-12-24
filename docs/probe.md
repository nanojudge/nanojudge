# Endpoint probe

## What it is

Before `nanojudge rank` or `nanojudge benchmark` uses a judge for the first time, NanoJudge sends the judge's endpoint one or two cheap test requests and records how it behaves. The results are saved to a local file. Later runs use the saved results instead of probing again. `nanojudge probe` runs a new probe of every judge in the config on demand.

## Why

NanoJudge relies on endpoints doing what they are asked: returning logprobs when requested, returning the requested number of top logprobs, not reasoning when `reasoning_effort = "none"`, and keeping to `max_tokens`. Endpoints don't always do this, and their documentation is often wrong or silent on these points.

If NanoJudge simply trusted an endpoint to respect its settings, a mismatch would only show up partway through a run, as failed judgements, wasted tokens, or skewed rankings. For example, a model that keeps reasoning with reasoning turned off can use up `max_tokens` before writing its verdict.

The probe checks the endpoint's behaviour directly with cheap prompts, so NanoJudge can reject settings the endpoint doesn't honour before a run starts.

## What it tests

The probe sends one request (two when `logprobs` is on), each with the judge's own settings (temperature, `top_p`, `presence_penalty`, `reasoning_effort`, `chat_template_kwargs`, and `provider`):

- **Main probe:** `max_tokens` capped at 16 (the default for pairwise runs with deliberation disabled) and the prompt "What is 347*629? Reply with only the number, repeated 20 times, one per line.", with no `logprobs` options. From this single reply, the probe checks:
  - **Responded:** whether the endpoint returned a usable chat completion.
  - **`max_tokens` respected:** whether `usage.completion_tokens` stayed at or below the token limit. Repeating a 6-digit number 20 times needs well over 16 tokens, so an endpoint that ignores `max_tokens` overflows the limit.
  - **Reasoned:** the model reasoned if the reply has reasoning text (`reasoning` or `reasoning_content`), reports reasoning tokens, or has `<think>` tags in the answer. It also reasoned if the reply used more completion tokens than the visible answer can account for: every token of the answer is at least one byte, so tokens beyond the answer's length in bytes (plus a few special tokens, like the end-of-turn token) are reasoning that the endpoint counted but didn't show. A 3-digit multiplication under a 16-token cap leaves a reasoning model with no visible answer at all.
- **Logprobs** (only when `logprobs` is on and the main probe responded): the judge's full `max_tokens`, `logprobs: true`, `top_logprobs: 10` (the number runs need), and the prompt "Reply with only the letter A.". Kept separate so an endpoint that rejects `logprobs` or `top_logprobs` with HTTP 400 still reports the main findings cleanly, and given the judge's full `max_tokens` so reasoning models have room to emit a visible token. Checks whether `choices[0].logprobs.content` is non-empty and records the smallest `top_logprobs` array length across the returned tokens.

Each finding is yes, no, or can't tell. The probe can't tell when the endpoint gives no usable reply, or leaves out the data a finding needs, such as the token counts.

The probe also records how long each request takes, in milliseconds.

## When runs refuse to start

A run refuses to start, listing every problem it finds, if a judge's probe shows any of these:

- The endpoint gave no usable reply to the probe.
- The endpoint doesn't keep to `max_tokens`.
- The judge sets `reasoning_effort = "none"`, but the model reasoned.
- The judge uses logprobs, but the endpoint returns none, or returns fewer top logprobs than runs ask for (10).

A "can't tell" finding counts against the judge. `rank` only checks judges with a weight above 0, since judges with weight 0 send no requests.

`--skip-probe` (on `rank` and `benchmark`) skips the check entirely: no probe is sent, no saved result is read, and nothing is refused.

## Storage

Probe results are saved to `probes.jsonl` in a `nanojudge` folder in the user data directory (`~/.local/share/nanojudge/` on Linux). The file is append-only: each probe adds a new line, and old records are never deleted or overwritten. Each record keeps the raw requests (never headers, so API keys stay out of the file) and responses along with the findings, so new findings can later be worked out from old probes without probing again.

A run uses the most recent record whose URL, model, `logprobs`, `reasoning_effort`, `chat_template_kwargs` and `provider` match the judge. Changing one of these settings starts a new probe; changing others, such as temperature, doesn't. If the latest probe got no usable reply or hit a transient request error (such as a connection error, timeout, 5xx, 200-body error, `finish_reason: "error"`, or blank reply), the next run probes again automatically instead of reusing the failed record. Records from an older version of the probe are ignored. After fixing an endpoint whose probe did respond but failed a check (such as missing logprobs), run `nanojudge probe` to replace its saved result.

## Routing endpoints are not supported

Some endpoints route one model name to different backends, which can differ in logprobs support and reasoning behaviour. A probe of such an endpoint only describes whichever backend served the probe, not the one that serves the run. Different requests in the same probe can even be served by different backends. The probe treats every endpoint as a single, consistent backend, so its results are not reliable for routing endpoints.

Point each judge at an endpoint that serves the model itself, such as the model provider's own API or your own server, rather than at a routing endpoint.

OpenRouter is a routing endpoint, so NanoJudge refuses OpenRouter judges unless they pin a provider with `provider`, which is sent as OpenRouter's `provider` request option:

```toml
provider = { only = ["xiaomi"], allow_fallbacks = false }
```

NanoJudge doesn't check what's in `provider`, only that it's set, so make sure it pins a single provider.
