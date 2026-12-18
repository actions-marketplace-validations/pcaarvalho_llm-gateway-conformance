# llm-gateway-conformance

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

| Check | What an agent trips over when it fails |
|---|---|
| `anthropic.messages.basic` | response shape, `usage`, `stop_reason` |
| `anthropic.messages.stream` | SSE event order, `message_stop`, usage in `message_delta`, strict UTF-8 |
| `anthropic.tools.forced_choice` | forced `tool_choice`, `tool_use` block, `tool_result` round trip |
| `anthropic.errors.shape` | 4xx JSON `{type:"error", error:{type}}` instead of HTML |
| `anthropic.count_tokens` | `/v1/messages/count_tokens` (warn only) |
| `openai.models` | `/v1/models` lists the model |
| `openai.chat.stream` | `[DONE]`, `stream_options.include_usage` |
| `openai.tools.forced_choice` | forced function call, JSON `arguments` |

- **Cost:** one run asks for at most 416 output tokens in total.
- **Requirements:** stdlib only, Python 3.10+.
- **Exit code:** 1 if any check fails.
- **Tests:** `python3 -m unittest test_gwcheck` runs against an in-process stub, with no network.

Status: PROTOTYPE (S4, growth T-021). Tested only against the stub. Not run against a real endpoint, not published.
