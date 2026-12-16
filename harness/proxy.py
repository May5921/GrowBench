"""Local OpenAI-compatible proxy: the only process that sees the real key.

- Listens on 127.0.0.1 only. Contestants get a dummy key + this base_url and
  run as a low-privilege user, so they cannot read this process's environ.
- Forwards POST /v1/chat/completions (incl. SSE streaming, Pi sends
  stream:true) and POST /v1/embeddings to the upstream, injecting the real
  key from OPENCODE_GO_API_KEY and an x-opencode-session header. The model is
  forced to the configured one so every contestant uses the same model.
- Counts input/output tokens, calls, latency; enforces a token budget and a
  call cap (HTTP 429 once exceeded, recorded in the log).
- JSONL log: hashes and usage only. Never the key, never the full prompt.
- MOCK=1: no key needed, deterministic fake replies, clearly marked mock.
  Mock results must never enter the real leaderboard (aggregate enforces).
- /embeddings: forwarded to the upstream; if the upstream does not support
  it, the upstream error is returned verbatim-ish with an explicit
  growbench note and recorded (mem0/OpenViking depend on this verdict).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import load_config


class ProxyState:
    def __init__(self, cfg, mock=False, budget=None, max_calls=None, log_path=None):
        self.cfg = cfg
        self.mock = mock
        self.budget = budget if budget is not None else 10 ** 12
        self.max_calls = max_calls if max_calls is not None else 10 ** 9
        self.log_path = log_path
        self.lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latency_ms_total = 0
        self.budget_exceeded = False
        self.embeddings_calls = 0
        self.embeddings_supported = None  # None=unknown, True/False after probe
        self.session = os.environ.get("OPENCODE_SESSION") or ("growbench-" + uuid.uuid4().hex[:16])

    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens

    def over_budget(self):
        return self.total_tokens >= self.budget or self.calls >= self.max_calls

    def record(self, entry):
        with self.lock:
            self.calls += 1
            self.input_tokens += entry.get("input_tokens", 0)
            self.output_tokens += entry.get("output_tokens", 0)
            self.latency_ms_total += entry.get("latency_ms", 0)
            if entry.get("budget_exceeded"):
                self.budget_exceeded = True
            if self.log_path:
                os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def stats(self):
        return {"mock": self.mock, "calls": self.calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "latency_ms_total": self.latency_ms_total,
                "budget": self.budget, "max_calls": self.max_calls,
                "budget_exceeded": self.budget_exceeded,
                "embeddings_calls": self.embeddings_calls,
                "embeddings_supported": self.embeddings_supported,
                "model": self.cfg["model"]}


def _hash_payload(payload):
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _est_tokens(text):
    return max(1, len(text or "") // 4)


def mock_chat_reply(payload):
    """Deterministic fake reply, explicitly marked. Never leaks answers."""
    msgs = payload.get("messages", [])
    text = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
    digest = hashlib.sha256(text.encode()).hexdigest()[:8]
    content = ("[MOCK] I don't know. (deterministic mock reply %s; "
               "pipeline smoke only, not a real model answer)" % digest)
    return content, _est_tokens(text), _est_tokens(content)


def mock_embedding(text, dim=384):
    seed = hashlib.sha256((text or "").encode()).digest()
    vec, i = [], 0
    while len(vec) < dim:
        vec.append((seed[i % len(seed)] / 255.0) - 0.5)
        i += 1
    return vec


class CurlResponse:
    """Upstream response via curl subprocess.

    Python urllib's TLS fingerprint + Actions datacenter IPs get 403 from
    Cloudflare in front of opencode.ai even with a sane UA (run #3: 218/218
    calls 403); curl's fingerprint passes locally to the auth layer. The
    real key goes in a 0600 curl config file (never argv, where ps would
    show it to the low-privilege contestant user), deleted on close.
    """
    def __init__(self, url, payload, headers):
        fd, self._cfg = tempfile.mkstemp(prefix="growbench-curl-")
        try:
            with os.fdopen(fd, "w") as f:
                for k, v in headers.items():
                    f.write('header = "%s: %s"\n' % (k, v.replace('"', '')))
        except Exception:
            os.unlink(self._cfg); raise
        self._proc = subprocess.Popen(
            ["curl", "-sS", "-N", "-i", "--max-time", "600",
             "-K", self._cfg, "-H", "Content-Type: application/json",
             "--data-binary", "@-", url],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        try:
            self._proc.stdin.write(json.dumps(payload).encode())
            self._proc.stdin.close()
        except BrokenPipeError:
            pass
        self.status = 502
        # parse header block(s) from -i output; skip 1xx (103 Early Hints
        # from Cloudflare precedes the real status block)
        status_line = b""
        while True:
            line = self._proc.stdout.readline()
            if not line:
                break
            if line.startswith(b"HTTP/"):
                status_line = line.lower()
                try: self.status = int(line.split()[1])
                except Exception: pass
            if line in (b"\r\n", b"\n"):
                # skip 1xx and proxy CONNECT tunnel block
                if 100 <= self.status < 200 or b"connection established" in status_line:
                    status_line = b""; continue
                break
    def read(self):
        return self._proc.stdout.read()
    def __iter__(self):
        return iter(self._proc.stdout.readline, b"")
    def close(self):
        try: self._proc.stdout.close()
        except Exception: pass
        try: self._proc.wait(timeout=5)
        except Exception: self._proc.kill()
        try: os.unlink(self._cfg)
        except OSError: pass
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def make_handler(state):
    cfg = state.cfg
    upstream = (os.environ.get("UPSTREAM_BASE_URL") or cfg["upstream_base_url"]).rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"ok": True, "mock": state.mock,
                                      "model": cfg["model"]})
            elif self.path in ("/stats", "/v1/stats"):
                self._send_json(200, state.stats())
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except ValueError:
                return self._send_json(400, {"error": {"message": "invalid JSON"}})
            path = self.path.rstrip("/")
            if path.endswith("/chat/completions"):
                self._chat(payload)
            elif path.endswith("/embeddings"):
                self._embeddings(payload)
            else:
                self._send_json(404, {"error": {"message": "unsupported path %s" % path}})

        # -- budget gate ----------------------------------------------------
        def _budget_gate(self, payload, kind):
            if state.over_budget():
                state.record({"ts": time.time(), "kind": kind, "mock": state.mock,
                              "req_hash": _hash_payload(payload), "status": 429,
                              "input_tokens": 0, "output_tokens": 0, "latency_ms": 0,
                              "budget_exceeded": True})
                self._send_json(429, {"error": {
                    "message": "GrowBench token/call budget exceeded",
                    "type": "growbench_budget_exceeded",
                    "total_tokens": state.total_tokens, "budget": state.budget}})
                return True
            return False

        def _upstream_request(self, suffix, payload, stream=False):
            key = os.environ.get("OPENCODE_GO_API_KEY", "")
            headers = {
                # urllib's default UA is banned by Cloudflare error 1010;
                # identify as the client we are proxying for.
                "User-Agent": "opencode/1.0.0 (growbench-proxy)",
                "Authorization": "Bearer " + key,
                "x-opencode-session": state.session,
                "Accept": "text/event-stream" if stream else "application/json"}
            transport = os.environ.get("PROXY_TRANSPORT", "curl")
            if transport == "curl" and shutil.which("curl"):
                return CurlResponse(upstream + suffix, payload, headers)
            req = urllib.request.Request(
                upstream + suffix, data=json.dumps(payload).encode(),
                method="POST",
                headers=dict(headers, **{"Content-Type": "application/json"}))
            try:
                return urllib.request.urlopen(req, timeout=600)
            except urllib.error.HTTPError as e:
                e.status = e.code
                return e

        # -- chat -------------------------------------------------------------
        def _chat(self, payload):
            if self._budget_gate(payload, "chat"):
                return
            payload = dict(payload)
            payload["model"] = cfg["model"]  # same model for everyone
            stream = bool(payload.get("stream"))
            start = time.time()
            if state.mock:
                content, tin, tout = mock_chat_reply(payload)
                if stream:
                    self._send_mock_sse(content, tin, tout)
                else:
                    self._send_json(200, {
                        "id": "mock-1", "object": "chat.completion",
                        "model": cfg["model"], "_growbench_mock": True,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant",
                                                 "content": content}}],
                        "usage": {"prompt_tokens": tin, "completion_tokens": tout,
                                  "total_tokens": tin + tout}})
                state.record({"ts": start, "kind": "chat", "mock": True,
                              "req_hash": _hash_payload(payload), "status": 200,
                              "input_tokens": tin, "output_tokens": tout,
                              "latency_ms": int((time.time() - start) * 1000),
                              "stream": stream})
                return
            if not os.environ.get("OPENCODE_GO_API_KEY"):
                return self._send_json(500, {"error": {
                    "message": "OPENCODE_GO_API_KEY not set in proxy process "
                               "(use MOCK=1 for pipeline smoke)"}})
            if stream:
                payload["stream_options"] = {"include_usage": True}
                self._chat_stream(payload, start)
            else:
                self._chat_once(payload, start)

        def _chat_once(self, payload, start):
            try:
                with self._upstream_request("/chat/completions", payload) as resp:
                    body = resp.read()
                    status = resp.status
            except Exception as e:  # network etc: explicit error, recorded
                body = json.dumps({"error": {"message": "upstream error: %s" % e}}).encode()
                status = 502
            tin = tout = 0
            try:
                usage = json.loads(body).get("usage") or {}
                tin = int(usage.get("prompt_tokens") or 0)
                tout = int(usage.get("completion_tokens") or 0)
            except Exception:
                pass
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            state.record({"ts": start, "kind": "chat", "mock": False,
                          "req_hash": _hash_payload(payload), "status": status,
                          "input_tokens": tin, "output_tokens": tout,
                          "latency_ms": int((time.time() - start) * 1000),
                          "stream": False})

        def _chat_stream(self, payload, start):
            """Relay SSE chunks verbatim; harvest usage from the final chunk."""
            tin = tout = 0
            status = 200
            try:
                resp = self._upstream_request("/chat/completions", payload, stream=True)
            except Exception as e:
                return self._send_json(502, {"error": {"message": "upstream error: %s" % e}})
            if resp.status != 200:
                body = resp.read(); resp.close()
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                state.record({"ts": start, "kind": "chat", "mock": False,
                              "req_hash": _hash_payload(payload), "status": resp.status,
                              "input_tokens": 0, "output_tokens": 0,
                              "latency_ms": int((time.time() - start) * 1000),
                              "stream": True})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for line in resp:
                    if line.startswith(b"data:") and b'"usage"' in line:
                        try:
                            usage = json.loads(line[5:]).get("usage") or {}
                            tin = int(usage.get("prompt_tokens") or tin)
                            tout = int(usage.get("completion_tokens") or tout)
                        except Exception:
                            pass
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                status = 499
            finally:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                except Exception:
                    pass
                resp.close()
            state.record({"ts": start, "kind": "chat", "mock": False,
                          "req_hash": _hash_payload(payload), "status": status,
                          "input_tokens": tin, "output_tokens": tout,
                          "latency_ms": int((time.time() - start) * 1000),
                          "stream": True})

        def _send_mock_sse(self, content, tin, tout):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunks = [
                {"id": "mock-1", "object": "chat.completion.chunk",
                 "model": cfg["model"], "_growbench_mock": True,
                 "choices": [{"index": 0, "delta": {"role": "assistant",
                                                     "content": content},
                              "finish_reason": None}]},
                {"id": "mock-1", "object": "chat.completion.chunk",
                 "model": cfg["model"], "_growbench_mock": True,
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": tin, "completion_tokens": tout,
                           "total_tokens": tin + tout}},
            ]
            for c in chunks:
                line = ("data: " + json.dumps(c) + "\n\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
            done = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))

        # -- embeddings ---------------------------------------------------------
        def _embeddings(self, payload):
            if self._budget_gate(payload, "embeddings"):
                return
            start = time.time()
            state.embeddings_calls += 1
            inp = payload.get("input", "")
            texts = inp if isinstance(inp, list) else [inp]
            if state.mock:
                dim = int(payload.get("dimensions") or 384)
                data = [{"object": "embedding", "index": i,
                         "embedding": mock_embedding(str(t), dim)}
                        for i, t in enumerate(texts)]
                tin = sum(_est_tokens(str(t)) for t in texts)
                state.embeddings_supported = True
                self._send_json(200, {"object": "list", "data": data,
                                      "model": payload.get("model", "mock-embedding"),
                                      "_growbench_mock": True,
                                      "usage": {"prompt_tokens": tin,
                                                "total_tokens": tin}})
                state.record({"ts": start, "kind": "embeddings", "mock": True,
                              "req_hash": _hash_payload(payload), "status": 200,
                              "input_tokens": tin, "output_tokens": 0,
                              "latency_ms": int((time.time() - start) * 1000)})
                return
            if not os.environ.get("OPENCODE_GO_API_KEY"):
                return self._send_json(500, {"error": {
                    "message": "OPENCODE_GO_API_KEY not set in proxy process"}})
            try:
                with self._upstream_request("/embeddings", payload) as resp:
                    body, status = resp.read(), resp.status
            except Exception as e:
                body, status = b"", 502
                body = json.dumps({"error": {"message": "upstream error: %s" % e}}).encode()
            supported = status == 200
            state.embeddings_supported = supported
            if not supported:
                # Explicit verdict so mem0/OpenViking adapters can fail clearly
                # instead of hanging or silently degrading.
                try:
                    obj = json.loads(body)
                except Exception:
                    obj = {"error": {"message": body[:500].decode("utf-8", "replace")}}
                obj.setdefault("error", {})["growbench_note"] = (
                    "upstream does not support /embeddings (HTTP %d); "
                    "contestants needing embeddings must use a local embedder "
                    "or be recorded not_run" % status)
                body = json.dumps(obj).encode()
            tin = 0
            try:
                tin = int((json.loads(body).get("usage") or {}).get("prompt_tokens") or 0)
            except Exception:
                pass
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            state.record({"ts": start, "kind": "embeddings", "mock": False,
                          "req_hash": _hash_payload(payload), "status": status,
                          "input_tokens": tin, "output_tokens": 0,
                          "latency_ms": int((time.time() - start) * 1000),
                          "embeddings_supported": supported})

    return Handler


def serve(host, port, state):
    server = ThreadingHTTPServer((host, port), make_handler(state))
    return server


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description="GrowBench local model proxy")
    ap.add_argument("--host", default=cfg.get("proxy_host", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(cfg.get("proxy_port", 8765)))
    ap.add_argument("--profile", default="small", choices=["small", "full"])
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--log", default="logs/proxy.jsonl")
    ap.add_argument("--mock", action="store_true",
                    help="deterministic fake replies (also MOCK=1)")
    args = ap.parse_args(argv)
    mock = args.mock or os.environ.get("MOCK") == "1"
    budget = args.budget if args.budget is not None else cfg["token_budget"][args.profile]
    max_calls = args.max_calls if args.max_calls is not None else cfg["max_calls"][args.profile]
    state = ProxyState(cfg, mock=mock, budget=budget, max_calls=max_calls,
                       log_path=args.log)
    server = serve(args.host, args.port, state)
    print("growbench proxy on http://%s:%d/v1 mock=%s budget=%d model=%s"
          % (args.host, args.port, mock, budget, cfg["model"]), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
