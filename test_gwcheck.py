"""Tests against an in-process stub gateway (no network, no paid calls)."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import gwcheck

MODE = {"broken": False, "reasoning": False}
SEEN = {}


def sse(handler, events, raw_tail=b""):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()
    for name, data in events:
        if name:
            handler.wfile.write(f"event: {name}\n".encode())
        handler.wfile.write(f"data: {data}\n\n".encode())
    handler.wfile.write(raw_tail)


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authed(self):
        key = self.headers.get("x-api-key") or (self.headers.get("Authorization") or "")[7:]
        SEEN["auth"] = "bearer" if self.headers.get("Authorization") else "x-api-key"
        if key == "bad-key":
            self._send(401, {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}})
            return False
        return True

    def do_GET(self):
        if not self._authed():
            return
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": "m1", "object": "model"}]})
        self._send(404, {"type": "error", "error": {"type": "not_found_error", "message": "nope"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self._authed():
            return
        SEEN.setdefault("bodies", []).append(body)
        broken = MODE["broken"]
        if self.path == "/v1/messages/count_tokens":
            if broken:
                return self._send(404, b"<html>not found</html>", "text/html")
            return self._send(200, {"input_tokens": 3})
        if self.path == "/v1/messages":
            if body["model"] != "m1":
                if broken:
                    return self._send(403, b"<html>blocked</html>", "text/html")
                return self._send(404, {"type": "error", "error": {"type": "not_found_error", "message": "model"}})
            if body.get("tool_choice", {}).get("type") == "tool":
                if MODE["reasoning"] and body.get("reasoning_effort") != "none":
                    return self._send(200, {"id": "msg_r", "type": "message", "role": "assistant", "model": "m1",
                                            "content": [{"type": "thinking", "thinking": "..."}],
                                            "stop_reason": "max_tokens",
                                            "usage": {"input_tokens": 10, "output_tokens": 128}})
                if broken:
                    return self._send(400, {"type": "error", "error": {"type": "invalid_request_error",
                                                                       "message": "tool_choice"}})
                return self._send(200, {"id": "msg_1", "type": "message", "role": "assistant", "model": "m1",
                                        "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                                     "input": {"city": "Lisbon"}}],
                                        "stop_reason": "tool_use",
                                        "usage": {"input_tokens": 10, "output_tokens": 5}})
            if body.get("stream"):
                ev = [("message_start", json.dumps({"type": "message_start", "message": {"id": "msg_2"}})),
                      ("content_block_start", json.dumps({"type": "content_block_start", "index": 0})),
                      ("ping", json.dumps({"type": "ping"})),
                      ("content_block_delta", json.dumps({"type": "content_block_delta", "index": 0,
                                                          "delta": {"type": "text_delta", "text": "1 2"}})),
                      ("content_block_stop", json.dumps({"type": "content_block_stop", "index": 0}))]
                if broken or MODE.get("no_usage_only"):
                    ev.append(("message_delta", json.dumps({"type": "message_delta",
                                                            "delta": {"stop_reason": "end_turn"}})))
                    if MODE.get("no_usage_only"):
                        ev.append(("message_stop", json.dumps({"type": "message_stop"})))
                else:
                    ev.append(("message_delta", json.dumps({"type": "message_delta",
                                                            "delta": {"stop_reason": "end_turn"},
                                                            "usage": {"output_tokens": 4}})))
                    ev.append(("message_stop", json.dumps({"type": "message_stop"})))
                return sse(self, ev)
            return self._send(200, {"id": "msg_3", "type": "message", "role": "assistant", "model": "m1",
                                    "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
                                    "usage": {"input_tokens": 5, "output_tokens": 1}})
        if self.path == "/v1/chat/completions":
            finish = "stop" if MODE.get("stop_finish") else "tool_calls"
            if body.get("stream") and body.get("tools"):
                parts = ['{"ci', 'ty": "Lis', 'bon"}']
                ev = [(None, json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}}]}))]
                ev += [(None, json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "function": {"arguments": part}}]}}]})) for part in parts]
                ev.append((None, json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})))
                ev.append((None, "[DONE]"))
                return sse(self, ev)
            if body.get("stream"):
                chunk = {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "1 2"}}]}
                ev = [(None, json.dumps(chunk))]
                if not broken:
                    ev.append((None, json.dumps({"object": "chat.completion.chunk", "choices": [],
                                                 "usage": {"prompt_tokens": 5, "completion_tokens": 3}})))
                    ev.append((None, "[DONE]"))
                    return sse(self, ev)
                return sse(self, ev, raw_tail=b"data: \xff\xfe\n\n")  # invalid UTF-8
            args = "not json" if broken else json.dumps({"city": "Lisbon"})
            return self._send(200, {"choices": [{"finish_reason": finish, "message": {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": args}}]}}]})
        self._send(404, {"error": "unknown path"})


class GwcheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def run_all(self, broken, key="test-key", **kw):
        MODE["broken"] = broken
        c = gwcheck.Ctx(self.base, self.base + "/v1", key, "m1", 5, **kw)
        return {r.check: r for r in gwcheck.run(c, ["anthropic", "openai"])}

    def test_conformant_gateway_passes_everything(self):
        res = self.run_all(False)
        self.assertEqual(len(res), 8)
        bad = {k: (r.status, r.detail) for k, r in res.items() if r.status != "PASS"}
        self.assertEqual(bad, {})

    def test_broken_gateway_findings(self):
        res = self.run_all(True)
        self.assertEqual(res["anthropic.messages.basic"].status, "PASS")
        s = res["anthropic.messages.stream"]
        self.assertEqual(s.status, "FAIL")
        self.assertIn("message_stop", s.detail)  # missing message_stop is a FAIL; missing usage alone is a WARN
        self.assertEqual(res["anthropic.tools.forced_choice"].status, "FAIL")
        self.assertIn("HTTP 400", res["anthropic.tools.forced_choice"].detail)
        self.assertEqual(res["anthropic.errors.shape"].status, "FAIL")
        self.assertIn("not JSON", res["anthropic.errors.shape"].detail)
        self.assertEqual(res["anthropic.count_tokens"].status, "WARN")
        self.assertEqual(res["openai.models"].status, "PASS")
        self.assertEqual(res["openai.chat.stream"].status, "FAIL")  # invalid UTF-8 aborts the check
        self.assertIn("UnicodeDecodeError", res["openai.chat.stream"].detail)
        self.assertEqual(res["openai.tools.forced_choice"].status, "FAIL")

    def test_rejected_key_stops_the_run(self):
        with self.assertRaises(gwcheck.AuthFailed):
            self.run_all(False, key="bad-key")
        import os
        os.environ["GWCHECK_API_KEY"] = "bad-key"
        self.assertEqual(gwcheck.main(["--model", "m1", "--anthropic-base-url", self.base]), 2)

    def test_reasoning_model_is_inconclusive_not_fail(self):
        MODE["reasoning"] = True
        try:
            res = self.run_all(False)
            self.assertEqual(res["anthropic.tools.forced_choice"].status, "WARN")
            self.assertIn("INCONCLUSIVE", res["anthropic.tools.forced_choice"].detail)
            res = self.run_all(False, extra={"reasoning_effort": "none"})
            self.assertEqual(res["anthropic.tools.forced_choice"].status, "PASS")
        finally:
            MODE["reasoning"] = False

    def test_bearer_auth_and_overrides(self):
        SEEN.clear()
        res = self.run_all(False, auth="bearer", extra={"reasoning_effort": "none"}, max_tokens=16)
        self.assertEqual({r.status for r in res.values()}, {"PASS"})
        gen = [b for b in SEEN["bodies"] if "max_tokens" in b and b["model"] == "m1"]
        self.assertTrue(gen and all(b["max_tokens"] == 16 and b["reasoning_effort"] == "none" for b in gen))
        gwcheck.AUTH_MODE["anthropic"] = "x-api-key"

    def test_missing_stream_usage_is_warning(self):
        MODE["no_usage_only"] = True
        try:
            res = self.run_all(False)
            self.assertEqual(res["anthropic.messages.stream"].status, "WARN")
            self.assertIn("usage.output_tokens", res["anthropic.messages.stream"].detail)
        finally:
            MODE["no_usage_only"] = False

    def test_finish_reason_stop_with_tool_calls_is_warning(self):
        MODE["stop_finish"] = True
        try:
            res = self.run_all(False)
            r = res["openai.tools.forced_choice"]
            self.assertEqual(r.status, "WARN")
            self.assertIn("non-stream finish_reason='stop'", r.detail)
            self.assertIn("stream finish_reason='stop'", r.detail)
        finally:
            MODE["stop_finish"] = False

    def test_streamed_tool_call_arguments_are_reassembled(self):
        res = self.run_all(False)
        self.assertEqual(res["openai.tools.forced_choice"].status, "PASS")
        self.assertIn("stream + non-stream", res["openai.tools.forced_choice"].detail)

    def test_plan_sends_nothing(self):
        self.assertEqual(gwcheck.main(["--model", "m1", "--anthropic-base-url", "http://127.0.0.1:9",
                                       "--openai-base-url", "http://127.0.0.1:9/v1", "--plan"]), 0)

    def test_key_never_printed(self):
        import contextlib
        import io
        import os
        MODE["broken"] = True
        os.environ["GWCHECK_API_KEY"] = "sk-secret-value-123"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gwcheck.main(["--model", "m1", "--anthropic-base-url", self.base,
                          "--openai-base-url", self.base + "/v1", "--json"])
        self.assertNotIn("sk-secret-value-123", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
