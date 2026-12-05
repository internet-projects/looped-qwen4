"""Small OpenAI-compatible server (one request at a time; others wait their turn).

POST /v1/chat/completions  (stream or not; thinking comes back as reasoning_content)
GET  /v1/models, /health
Extra request fields: loop_passes (1-3), loopcd_omega, top_k,
chat_template_kwargs.enable_thinking (default true).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import GenConfig, LoopedQwen4


def make_server(engine: LoopedQwen4, host: str = "127.0.0.1", port: int = 8090, model_name: str = "looped-qwen4",
                default_passes: int = 2, default_omega=None, max_tokens_cap: int = 32768):
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [{"id": model_name, "object": "model",
                                                             "owned_by": "local"}]})
            elif self.path.rstrip("/") == "/health":
                self._json(200, {"status": "ok", "passes": engine.passes, "backend": engine.backend})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
                messages = req["messages"]
                passes = int(req.get("loop_passes", default_passes))
                omega = req.get("loopcd_omega", default_omega)
                think = bool((req.get("chat_template_kwargs") or {}).get("enable_thinking", True))
                stop = req.get("stop") or ()
                if isinstance(stop, str):
                    stop = (stop,)
                mt = req.get("max_completion_tokens") or req.get("max_tokens") or 4096
                cfg = GenConfig(max_tokens=min(int(mt), max_tokens_cap),
                                temperature=float(req.get("temperature", 0.6)),
                                top_p=float(req.get("top_p", 0.95)), top_k=int(req.get("top_k", 20)),
                                stop=tuple(stop), seed=req.get("seed"))
            except Exception as e:  # bad request
                return self._json(400, {"error": {"message": f"bad request: {e}"}})
            stream = bool(req.get("stream", False))
            include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
            rid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            with lock:
                try:
                    engine.set_passes(passes, omega)
                    ids = engine.encode_chat(messages, enable_thinking=think, tools=req.get("tools"))
                    events = engine.generate(ids, cfg)
                    if stream:
                        self._stream(events, rid, created, include_usage)
                    else:
                        self._whole(events, rid, created)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                except Exception as e:
                    try:
                        self._json(500, {"error": {"message": str(e)}})
                    except Exception:
                        pass

        def _chunk(self, rid, created, delta, finish=None, usage=None):
            obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if delta is not None else []}
            if usage is not None:
                obj["usage"] = usage
            data = b"data: " + json.dumps(obj).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def _stream(self, events, rid, created, include_usage):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(rid, created, {"role": "assistant", "content": ""})
            info = {}
            for ev in events:
                if ev.kind == "reasoning":
                    self._chunk(rid, created, {"reasoning_content": ev.text})
                elif ev.kind == "content":
                    self._chunk(rid, created, {"content": ev.text})
                else:
                    info = ev.info
            self._chunk(rid, created, {}, finish=info.get("finish_reason", "stop"))
            if include_usage:
                self._chunk(rid, created, None, usage=_usage(info))
            done = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))
            self.wfile.flush()

        def _whole(self, events, rid, created):
            parts = {"reasoning": [], "content": []}
            info = {}
            for ev in events:
                if ev.kind == "done":
                    info = ev.info
                else:
                    parts[ev.kind].append(ev.text)
            msg = {"role": "assistant", "content": "".join(parts["content"])}
            if parts["reasoning"]:
                msg["reasoning_content"] = "".join(parts["reasoning"])
            self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model_name,
                             "choices": [{"index": 0, "message": msg,
                                          "finish_reason": info.get("finish_reason", "stop")}],
                             "usage": _usage(info),
                             "loop": {k: info.get(k) for k in ("passes", "loopcd_omega", "decode_tok_s",
                                                               "prefill_tok_s", "peak_gb")}})

    return ThreadingHTTPServer((host, port), H)


def _usage(info):
    p, c = int(info.get("prompt_tokens", 0)), int(info.get("completion_tokens", 0))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
