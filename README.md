# llm-gateway-conformance

[![test](https://github.com/pcaarvalho/llm-gateway-conformance/actions/workflows/test.yml/badge.svg)](https://github.com/pcaarvalho/llm-gateway-conformance/actions/workflows/test.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![stdlib only](https://img.shields.io/badge/dependencies-none-brightgreen.svg)

Does your LLM gateway speak **Anthropic Messages** and **OpenAI Chat Completions** the way coding agents expect?

Pointing Claude Code (`ANTHROPIC_BASE_URL`), OpenCode or Cline at a proxy or third-party gateway fails in ways that are hard to trace back. Examples:
- a forced `tool_choice` rejected with 400;
- a stream that ends without `message_stop` or without usage;
- an HTML error page where the agent expects a JSON error;
- invalid UTF-8 in the SSE stream.

`gwcheck.py` sends a few small requests and reports each of these, check by check.

```bash
export GWCHECK_API_KEY=...            # read from the environment, never printed
python3 gwcheck.py --model <model-id> \
  --anthropic-base-url https://your-gateway.example \
  --openai-base-url https://your-gateway.example/v1
python3 gwcheck.py ... --plan         # list the requests and their max_tokens; sends nothing
```

Options:
- `--auth bearer`: send the key as `Authorization: Bearer`, which is how Claude Code sends `ANTHROPIC_AUTH_TOKEN`. The default `x-api-key` matches `ANTHROPIC_API_KEY`.
- `--extra-body '{"reasoning_effort": "none"}'`: merged into every generation request.
- `--max-tokens N`: overrides each check's cap.

A reasoning model that spends its budget before calling the tool is reported as `INCONCLUSIVE`, not as a failure. A rejected key stops the run with exit code 2 before any check, so a bad key is never reported as non-conformance.

| Check | What an agent trips over when it fails |
|---|---|
| `anthropic.messages.basic` | response shape, `usage`, `stop_reason` |
| `anthropic.messages.stream` | SSE event order, `message_stop`, strict UTF-8 (missing usage in `message_delta` is a warning) |
| `anthropic.tools.forced_choice` | forced `tool_choice`, `tool_use` block, `tool_result` round trip |
| `anthropic.errors.shape` | 4xx JSON `{type:"error", error:{type}}` instead of HTML |
| `anthropic.count_tokens` | `/v1/messages/count_tokens` (warn only) |
| `openai.models` | `/v1/models` lists the model |
| `openai.chat.stream` | `[DONE]`, `stream_options.include_usage` |
| `openai.tools.forced_choice` | forced function call, non-streaming and streaming: `tool_calls` present, JSON `arguments` (reassembled from stream deltas); `finish_reason` other than `tool_calls` is a warning, since clients that wait for it drop the calls |

- **Cost:** one run asks for at most 544 output tokens in total.
- **Requirements:** stdlib only, Python 3.10+.
- **Exit code:** 1 if any check fails, 2 if the key is rejected.
- **Tests:** `python3 -m unittest test_gwcheck` runs against an in-process stub, with no network.

## GitHub Action

Run the checks in CI, e.g. after every deploy of your gateway. The job fails if any check fails (exit 1) or the key is rejected (exit 2); warnings don't fail it.

```yaml
jobs:
  gateway-conformance:
    runs-on: ubuntu-latest
    steps:
      - uses: pcaarvalho/llm-gateway-conformance@main
        with:
          model: your-model-id
          anthropic-base-url: https://your-gateway.example
          openai-base-url: https://your-gateway.example/v1
          api-key: ${{ secrets.GATEWAY_API_KEY }}
          # optional: suite (anthropic|openai|all), auth (x-api-key|bearer),
          # extra-body ('{"reasoning_effort": "none"}'), max-tokens, timeout
```

- The key goes in through an environment variable and is never printed. Pass it from a secret.
- `plan: "true"` lists the requests and their `max_tokens` for the given base URLs, sends nothing and needs no key.
- The results are written to the job summary, and the error annotation says which case failed the job.
- The action is self-tested in [`.github/workflows/action-selftest.yml`](.github/workflows/action-selftest.yml) against the in-process stub: a conformant stub passes, a broken one fails the job, and so does a rejected key.

## Background

[Pointing Claude Code at a third-party gateway: 8 things that break, and how to check them in 30 seconds](https://scrokroad.hashnode.dev/pointing-claude-code-at-a-third-party-gateway-8-things-that-break-and-how-to-check-them-in-30-seconds) walks through each check, the public issues behind it and the relevant parts of the Anthropic and OpenAI specs.

## Example run (2026-12-18)

This is one run against one endpoint on one date, not a benchmark or a ranking. Gateways change, so run the checks yourself.
- **Endpoint:** [Scrokroad](https://scrokroad.com/?utm_source=github-gwcheck&utm_medium=repo&utm_campaign=distribution-1217&utm_content=readme), maintained by the authors of this tool.
- **Run:** model `qwen4-35b-uncensored`, `--auth bearer --extra-body '{"reasoning_effort": "none"}' --max-tokens 64`.
- **Cost of the run:** US$0.000121 (6 generation requests).

```text
PASS  anthropic.messages.basic
PASS  anthropic.messages.stream
PASS  anthropic.tools.forced_choice    tool_use + tool_result round trip
PASS  anthropic.errors.shape           HTTP 404 not_found_error
PASS  anthropic.count_tokens           input_tokens=26
PASS  openai.models                    12 models, 'qwen4-35b-uncensored' listed
PASS  openai.chat.stream
PASS  openai.tools.forced_choice       get_weather

8 pass, 0 warn, 0 fail
```

## Contributing
Issues and PRs welcome, especially new checks for behaviour an agent relies on. Please include the agent and version, and a minimal request and response.
- **Never paste keys.**
- Redact any third-party gateway's identifying details you aren't allowed to share.

Maintained by the Scrokroad team · hello@scrokroad.com · License: [MIT](LICENSE)
