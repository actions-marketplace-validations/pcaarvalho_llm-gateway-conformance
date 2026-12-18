#!/usr/bin/env python3
"""llm-gateway-conformance: does an endpoint speak Anthropic Messages / OpenAI Chat Completions the way coding agents
expect?

Coding agents (Claude Code, OpenCode, Cline, ...) pointed at a third-party gateway via ANTHROPIC_BASE_URL or an
OpenAI base URL fail in ways that are hard to diagnose: a forced tool_choice rejected, SSE events out of order, usage
missing from the stream, an HTML error page instead of a JSON error. This script sends a handful of small requests
and reports, check by check, what the agent will trip over.

Stdlib only. The key is read from the environment, never printed. Every paid check uses a small max_tokens; run with
--plan to see the requests (and their max_tokens) without sending anything.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

VERSION = "0.1.0"
USER_AGENT = f"llm-gateway-conformance/{VERSION}"
TOOL = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
OPENAI_TOOL = {
    "type": "function",
    "function": {"name": TOOL["name"], "description": TOOL["description"], "parameters": TOOL["input_schema"]},
}


@dataclass
class Result:
    check: str
    status: str  # PASS | FAIL | WARN | SKIP
    detail: str = ""
    paid: bool = False


@dataclass
class Ctx:
    anthropic_base: str
    openai_base: str
    key: str
    model: str
    timeout: float
    auth: str = "x-api-key"  # how the Anthropic suite sends the key: x-api-key | bearer
    extra: dict = field(default_factory=dict)  # merged into every generation request (e.g. reasoning_effort)
    max_tokens: int | None = None  # overrides every check's max_tokens
    results: list[Result] = field(default_factory=list)

    def gen(self, body: dict) -> dict:
        out = {**body, **self.extra}
        if self.max_tokens is not None and "max_tokens" in out:
            out["max_tokens"] = self.max_tokens
        return out


class HttpError(Exception):
    def __init__(self, status: int, body: bytes, content_type: str):
        super().__init__(f"HTTP {status}")
        self.status, self.body, self.content_type = status, body, content_type


AUTH_MODE = {"anthropic": "x-api-key"}


def _request(url: str, key: str, body: dict | None, timeout: float, anthropic: bool, method: str | None = None):
    headers = {"User-Agent": USER_AGENT, "Content-Type": "application/json"}
    if anthropic:
        headers["anthropic-version"] = "2023-06-01"
        if AUTH_MODE["anthropic"] == "bearer":
            headers["Authorization"] = f"Bearer {key}"
        else:
            headers["x-api-key"] = key
    else:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data else "GET"))
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise HttpError(e.code, e.read(), e.headers.get("Content-Type", "")) from None


def _json(url, key, body, timeout, anthropic):
    with _request(url, key, body, timeout, anthropic) as r:
        return json.loads(r.read())


def _sse(url, key, body, timeout, anthropic):
    """Yield (event, data) pairs. Raises ValueError on bytes that are not valid UTF-8."""
    with _request(url, key, body, timeout, anthropic) as r:
        ctype = r.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype:
            raise ValueError(f"Content-Type is {ctype!r}, expected text/event-stream")
        event, data = None, []
        for raw in r:
            line = raw.decode("utf-8")  # strict: invalid UTF-8 is a finding, not a silent U+FFFD
            line = line.rstrip("\r\n")
            if not line:
                if data:
                    yield event, "\n".join(data)
                event, data = None, []
                continue
            if line.startswith(":"):
                continue
            name, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if name == "event":
                event = value
            elif name == "data":
                data.append(value)
        if data:
            yield event, "\n".join(data)


# ---------------------------------------------------------------- Anthropic Messages checks

def a_messages_basic(c: Ctx) -> Result:
    body = {"model": c.model, "max_tokens": 32, "messages": [{"role": "user", "content": "Reply with the word OK."}]}
    body = c.gen(body)
    r = _json(f"{c.anthropic_base}/v1/messages", c.key, body, c.timeout, True)
    problems = []
    if r.get("type") != "message":
        problems.append(f"type={r.get('type')!r}")
    if r.get("role") != "assistant":
        problems.append(f"role={r.get('role')!r}")
    if not isinstance(r.get("content"), list):
        problems.append("content is not a list of blocks")
    usage = r.get("usage") or {}
    for k in ("input_tokens", "output_tokens"):
        if not isinstance(usage.get(k), int):
            problems.append(f"usage.{k} missing")
    if r.get("stop_reason") not in ("end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal"):
        problems.append(f"stop_reason={r.get('stop_reason')!r}")
    return Result("anthropic.messages.basic", "FAIL" if problems else "PASS", "; ".join(problems), paid=True)


ORDER = ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta",
         "message_stop"]


def a_messages_stream(c: Ctx) -> Result:
    body = {"model": c.model, "max_tokens": 32, "stream": True,
            "messages": [{"role": "user", "content": "Count from 1 to 5."}]}
    body = c.gen(body)
    seen, problems, unknown, out_tokens = [], [], [], None
    for event, data in _sse(f"{c.anthropic_base}/v1/messages", c.key, body, c.timeout, True):
        payload = json.loads(data)
        etype = payload.get("type")
        if event and event != etype:
            problems.append(f"event name {event!r} != data.type {etype!r}")
        if etype == "error":
            return Result("anthropic.messages.stream", "FAIL", f"error event: {payload.get('error')}", paid=True)
        if etype == "ping":
            continue
        seen.append(etype)
        if etype == "message_delta":
            out_tokens = (payload.get("usage") or {}).get("output_tokens")
    if not seen or seen[0] != "message_start":
        problems.append("first event is not message_start")
    if not seen or seen[-1] != "message_stop":
        problems.append("last event is not message_stop")
    last = -1
    for etype in seen:
        if etype in ORDER:
            idx = ORDER.index(etype)
            # deltas/starts/stops repeat per block; only message_* must be monotonic
            if etype.startswith("message_") and idx < last:
                problems.append(f"{etype} out of order")
            if etype.startswith("message_"):
                last = idx
        else:
            unknown.append(etype)
    warnings = [f"unknown event types {sorted(set(unknown))}"] if unknown else []
    if out_tokens is None:
        # The API's own examples usually carry usage on message_delta, but not always (e.g. some thinking streams),
        # so a missing count is a warning: clients that read it fall back to estimates.
        warnings.append("no usage.output_tokens on message_delta (clients that read it fall back to estimates)")
    if not problems and warnings:
        return Result("anthropic.messages.stream", "WARN", "; ".join(warnings), paid=True)
    return Result("anthropic.messages.stream", "FAIL" if problems else "PASS", "; ".join(sorted(set(problems))),
                  paid=True)


def a_tool_forced(c: Ctx) -> Result:
    body = {"model": c.model, "max_tokens": 128, "tools": [TOOL],
            "tool_choice": {"type": "tool", "name": TOOL["name"]},
            "messages": [{"role": "user", "content": "What is the weather in Lisbon?"}]}
    body = c.gen(body)
    try:
        r = _json(f"{c.anthropic_base}/v1/messages", c.key, body, c.timeout, True)
    except HttpError as e:
        return Result("anthropic.tools.forced_choice", "FAIL",
                      f"HTTP {e.status} on forced tool_choice (agents that force a tool, e.g. web search, break)",
                      paid=True)
    blocks = [b for b in r.get("content", []) if b.get("type") == "tool_use"]
    if not blocks:
        if r.get("stop_reason") == "max_tokens":
            return Result("anthropic.tools.forced_choice", "WARN",
                          "INCONCLUSIVE: hit max_tokens before a tool_use block (reasoning model? raise --max-tokens "
                          "or pass --extra-body reasoning_effort)", paid=True)
        return Result("anthropic.tools.forced_choice", "FAIL", "no tool_use block returned", paid=True)
    b = blocks[0]
    problems = []
    if b.get("name") != TOOL["name"]:
        problems.append(f"tool name {b.get('name')!r}")
    if not isinstance(b.get("input"), dict):
        problems.append("tool_use.input is not a JSON object")
    if not str(b.get("id", "")).strip():
        problems.append("tool_use.id empty")
    if r.get("stop_reason") != "tool_use":
        problems.append(f"stop_reason={r.get('stop_reason')!r}, expected 'tool_use'")
    if problems:
        return Result("anthropic.tools.forced_choice", "FAIL", "; ".join(problems), paid=True)
    # round trip: send the tool_result back
    follow = {"model": c.model, "max_tokens": 64, "tools": [TOOL], "messages": [
        body["messages"][0],
        {"role": "assistant", "content": r["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": "18C, clear sky"}]},
    ]}
    follow = c.gen(follow)
    try:
        r2 = _json(f"{c.anthropic_base}/v1/messages", c.key, follow, c.timeout, True)
    except HttpError as e:
        return Result("anthropic.tools.forced_choice", "FAIL", f"tool_result round trip: HTTP {e.status}", paid=True)
    if r2.get("type") != "message":
        return Result("anthropic.tools.forced_choice", "FAIL", "tool_result round trip: not a message", paid=True)
    return Result("anthropic.tools.forced_choice", "PASS", "tool_use + tool_result round trip", paid=True)


def a_error_shape(c: Ctx) -> Result:
    body = {"model": "this-model-does-not-exist-gwcheck", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]}
    try:
        _json(f"{c.anthropic_base}/v1/messages", c.key, body, c.timeout, True)
    except HttpError as e:
        if not (400 <= e.status < 500):
            return Result("anthropic.errors.shape", "FAIL", f"unknown model gives HTTP {e.status}, expected 4xx")
        try:
            j = json.loads(e.body)
        except ValueError:
            return Result("anthropic.errors.shape", "FAIL",
                          f"HTTP {e.status} body is not JSON ({e.content_type or 'no content-type'}); "
                          "agents misclassify it (e.g. as an auth failure)")
        if j.get("type") != "error" or not isinstance(j.get("error"), dict) or "type" not in j["error"]:
            return Result("anthropic.errors.shape", "WARN", f"HTTP {e.status} JSON lacks {{type:'error', error:{{type}}}}")
        return Result("anthropic.errors.shape", "PASS", f"HTTP {e.status} {j['error']['type']}")
    return Result("anthropic.errors.shape", "FAIL", "unknown model accepted (HTTP 2xx)")


def a_count_tokens(c: Ctx) -> Result:
    body = {"model": c.model, "messages": [{"role": "user", "content": "hello"}]}
    try:
        r = _json(f"{c.anthropic_base}/v1/messages/count_tokens", c.key, body, c.timeout, True)
    except HttpError as e:
        return Result("anthropic.count_tokens", "WARN", f"HTTP {e.status}: agents fall back to estimates")
    if isinstance(r.get("input_tokens"), int):
        return Result("anthropic.count_tokens", "PASS", f"input_tokens={r['input_tokens']}")
    return Result("anthropic.count_tokens", "WARN", "no integer input_tokens")


# ---------------------------------------------------------------- OpenAI Chat Completions checks

def o_models(c: Ctx) -> Result:
    try:
        r = _json(f"{c.openai_base}/models", c.key, None, c.timeout, False)
    except HttpError as e:
        return Result("openai.models", "FAIL", f"HTTP {e.status}")
    ids = [m.get("id") for m in r.get("data", []) if isinstance(m, dict)]
    if not ids:
        return Result("openai.models", "FAIL", "no data[].id")
    if c.model not in ids:
        return Result("openai.models", "WARN", f"{c.model!r} not in /models ({len(ids)} ids)")
    return Result("openai.models", "PASS", f"{len(ids)} models, {c.model!r} listed")


def o_chat_stream(c: Ctx) -> Result:
    body = {"model": c.model, "max_tokens": 32, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "Count from 1 to 5."}]}
    body = c.gen(body)
    got_done, usage, chunks, problems = False, None, 0, []
    for _event, data in _sse(f"{c.openai_base}/chat/completions", c.key, body, c.timeout, False):
        if data.strip() == "[DONE]":
            got_done = True
            continue
        j = json.loads(data)
        if j.get("object") != "chat.completion.chunk":
            problems.append(f"object={j.get('object')!r}")
        chunks += 1
        if j.get("usage"):
            usage = j["usage"]
    if not got_done:
        problems.append("no data: [DONE]")
    if not usage:
        problems.append("stream_options.include_usage ignored: no usage chunk")
    if chunks == 0:
        problems.append("no chunks")
    return Result("openai.chat.stream", "FAIL" if problems else "PASS", "; ".join(sorted(set(problems))), paid=True)


FINISH_NOTE = ("clients that act on tool calls only when finish_reason is 'tool_calls' will drop these calls "
               "(the turn then looks finished)")


def _stream_tool_calls(c: Ctx, body: dict) -> tuple[list[dict], str | None]:
    """Accumulate streamed tool_call deltas by index; return (calls, last non-null finish_reason)."""
    calls: dict[int, dict] = {}
    finish = None
    for _event, data in _sse(f"{c.openai_base}/chat/completions", c.key, {**body, "stream": True}, c.timeout, False):
        if data.strip() == "[DONE]":
            continue
        for choice in json.loads(data).get("choices") or []:
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            for delta in (choice.get("delta") or {}).get("tool_calls") or []:
                slot = calls.setdefault(delta.get("index", 0), {"name": "", "arguments": ""})
                fn = delta.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    return [calls[i] for i in sorted(calls)], finish


def o_tool_call(c: Ctx) -> Result:
    """Forced function call, non-streaming and streaming: tool_calls present, JSON arguments, finish_reason."""
    name = "openai.tools.forced_choice"
    body = {"model": c.model, "max_tokens": 128, "tools": [OPENAI_TOOL],
            "tool_choice": {"type": "function", "function": {"name": TOOL["name"]}},
            "messages": [{"role": "user", "content": "What is the weather in Lisbon?"}]}
    body = c.gen(body)
    warnings: list[str] = []
    try:
        r = _json(f"{c.openai_base}/chat/completions", c.key, body, c.timeout, False)
    except HttpError as e:
        return Result(name, "FAIL", f"HTTP {e.status} on forced tool_choice", paid=True)
    choice = (r.get("choices") or [{}])[0]
    calls = (choice.get("message") or {}).get("tool_calls") or []
    if not calls:
        if choice.get("finish_reason") == "length":
            return Result(name, "WARN", "INCONCLUSIVE: hit max_tokens before a tool call (raise --max-tokens)", paid=True)
        return Result(name, "FAIL", "no tool_calls", paid=True)
    try:
        json.loads(calls[0]["function"]["arguments"])
    except (KeyError, TypeError, ValueError):
        return Result(name, "FAIL", "function.arguments is not a JSON string", paid=True)
    if choice.get("finish_reason") != "tool_calls":
        warnings.append(f"non-stream finish_reason={choice.get('finish_reason')!r} with tool_calls present: {FINISH_NOTE}")

    try:
        scalls, sfinish = _stream_tool_calls(c, body)
    except HttpError as e:
        return Result(name, "FAIL", f"stream: HTTP {e.status} on forced tool_choice", paid=True)
    if not scalls:
        if sfinish == "length":
            warnings.append("stream: INCONCLUSIVE, hit max_tokens before a tool call")
        else:
            return Result(name, "FAIL", f"stream: no tool_call deltas (finish_reason={sfinish!r})", paid=True)
    else:
        try:
            json.loads(scalls[0]["arguments"])
        except ValueError:
            return Result(name, "FAIL", "stream: concatenated function.arguments is not JSON", paid=True)
        if sfinish != "tool_calls":
            warnings.append(f"stream finish_reason={sfinish!r} with tool_calls present: {FINISH_NOTE}")
    if warnings:
        return Result(name, "WARN", "; ".join(warnings), paid=True)
    return Result(name, "PASS", f"{calls[0]['function']['name']}, stream + non-stream, finish_reason tool_calls", paid=True)


CHECKS = {
    "anthropic": [a_messages_basic, a_messages_stream, a_tool_forced, a_error_shape, a_count_tokens],
    "openai": [o_models, o_chat_stream, o_tool_call],
}
NAMES = {"a_messages_basic": "anthropic.messages.basic", "a_messages_stream": "anthropic.messages.stream",
         "a_tool_forced": "anthropic.tools.forced_choice", "a_error_shape": "anthropic.errors.shape",
         "a_count_tokens": "anthropic.count_tokens", "o_models": "openai.models", "o_chat_stream": "openai.chat.stream",
         "o_tool_call": "openai.tools.forced_choice"}
# max_tokens each paid check may generate (tool check = 2 requests)
PLAN = {"a_messages_basic": 32, "a_messages_stream": 32, "a_tool_forced": 128 + 64, "o_chat_stream": 32,
        "o_tool_call": 128 + 128}


class AuthFailed(Exception):
    pass


def preflight(c: Ctx, suites: list[str]) -> None:
    """GET /v1/models with the key: a 401/403 here is a key problem, not a conformance finding. Free (no inference)."""
    if "openai" in suites:
        url, anthropic = f"{c.openai_base}/models", False
    else:
        url, anthropic = f"{c.anthropic_base}/v1/models", True
    try:
        _request(url, c.key, None, c.timeout, anthropic).close()
    except HttpError as e:
        if e.status in (401, 403):
            raise AuthFailed(f"HTTP {e.status} on GET /models: "
                             "the key was rejected; fix the key or --auth before reading any result") from None


def run(c: Ctx, suites: list[str]) -> list[Result]:
    AUTH_MODE["anthropic"] = c.auth
    preflight(c, suites)
    for suite in suites:
        for fn in CHECKS[suite]:
            t0 = time.monotonic()
            try:
                res = fn(c)
            except HttpError as e:
                res = Result(NAMES[fn.__name__], "FAIL", f"HTTP {e.status}")
            except (ValueError, UnicodeDecodeError) as e:
                res = Result(NAMES[fn.__name__], "FAIL", f"{type(e).__name__}: {e}")
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                res = Result(NAMES[fn.__name__], "FAIL", f"network: {type(e).__name__}")
            res.detail = (res.detail + f" ({time.monotonic() - t0:.1f}s)").strip()
            c.results.append(res)
    return c.results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--anthropic-base-url", default=os.environ.get("ANTHROPIC_BASE_URL", ""),
                   help="base URL without /v1 (as for ANTHROPIC_BASE_URL)")
    p.add_argument("--openai-base-url", default=os.environ.get("OPENAI_BASE_URL", ""),
                   help="base URL including /v1 (as for OPENAI_BASE_URL)")
    p.add_argument("--model", required=True)
    p.add_argument("--key-env", default="GWCHECK_API_KEY", help="environment variable holding the API key")
    p.add_argument("--suite", choices=["anthropic", "openai", "all"], default="all")
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--auth", choices=["x-api-key", "bearer"], default="x-api-key",
                   help="how the Anthropic suite sends the key (Claude Code: ANTHROPIC_API_KEY -> x-api-key, "
                        "ANTHROPIC_AUTH_TOKEN -> bearer)")
    p.add_argument("--extra-body", default="{}",
                   help='JSON merged into every generation request, e.g. \'{"reasoning_effort": "none"}\'')
    p.add_argument("--max-tokens", type=int, help="override max_tokens of every generation check")
    p.add_argument("--plan", action="store_true", help="list the checks and their max_tokens; send nothing")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    a = p.parse_args(argv)

    suites = ["anthropic", "openai"] if a.suite == "all" else [a.suite]
    suites = [s for s in suites if (a.anthropic_base_url if s == "anthropic" else a.openai_base_url)]
    if not suites:
        p.error("give --anthropic-base-url and/or --openai-base-url")
    if a.plan:
        for s in suites:
            for fn in CHECKS[s]:
                mt = PLAN.get(fn.__name__)
                if mt and a.max_tokens is not None:
                    mt = a.max_tokens * (2 if fn.__name__ in ("a_tool_forced", "o_tool_call") else 1)
                print(f"{s:9} {fn.__name__:20} {'max_tokens ' + str(mt) if mt else 'no generation'}")
        total = sum((a.max_tokens * (2 if f.__name__ in ("a_tool_forced", "o_tool_call") else 1) if a.max_tokens is not None
                     else PLAN[f.__name__]) for s in suites for f in CHECKS[s] if f.__name__ in PLAN)
        print(f"total max output tokens: {total}")
        return 0
    key = os.environ.get(a.key_env, "")
    if not key:
        p.error(f"set {a.key_env} (the key is read from the environment and never printed)")
    try:
        extra = json.loads(a.extra_body)
        assert isinstance(extra, dict)
    except (ValueError, AssertionError):
        p.error("--extra-body must be a JSON object")
    c = Ctx(a.anthropic_base_url.rstrip("/"), a.openai_base_url.rstrip("/"), key, a.model, a.timeout,
            auth=a.auth, extra=extra, max_tokens=a.max_tokens)
    try:
        results = run(c, suites)
    except AuthFailed as e:
        print(f"AUTH  {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps([r.__dict__ for r in results], indent=2))
    else:
        for r in results:
            print(f"{r.status:4}  {r.check:32} {r.detail}")
        n = {s: sum(r.status == s for r in results) for s in ("PASS", "WARN", "FAIL")}
        print(f"\n{n['PASS']} pass, {n['WARN']} warn, {n['FAIL']} fail")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
