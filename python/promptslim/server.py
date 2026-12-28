"""Small REST API (standard library only).

POST /count     {"text", "model"?}
POST /optimize  {"text", "level"?: "safe"|"aggressive", "llm"?: "provider:model"}
POST /check     {"original", "optimized"}
POST /scan      {"folder"}
POST /slim      {"text", "budget"?, "query"?, "level"?, "answer"?, "fill"?}
POST /context   {"text", "query"?, "budget"?, "ratio"?, "fill"?}
POST /tool-output {"text", "max_items"?, "max_lines"?, "format"?}
POST /outline   {"text", "query"?}
POST /analyze   {"text", "provider"?, "calls_per_day"?, "price_in"?, "price_out"?}
POST /guard     {"original", "optimized", "cases": [...], "model", "judge"?, "tolerance"?}
POST /auto      {"text", "cases"?: [...], "model"?, "judge"?, "use_llm"?}
GET  /health

Binds to 127.0.0.1 by default. Set PROMPTSLIM_API_TOKEN to require
"Authorization: Bearer <token>" (do this before exposing it beyond your
machine: /guard and /auto spend money on your model account).
"""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import core

MAX_BODY = 2_000_000


def handle(path: str, body: dict) -> dict:
    if path == "/count":
        from .providers import count_tokens

        n, exact = count_tokens(body["text"], body.get("model"))
        return {"tokens": n, "exact": exact}
    if path == "/optimize":
        res = core.optimize(body["text"], body.get("level", "safe"))
        if body.get("llm"):
            from .guard import llm_rewrite
            from .providers import get_provider

            res.optimized = llm_rewrite(res.optimized, get_provider(body["llm"]))
            res.tokens_after = core.estimate_tokens(res.optimized)
            res.check = core.check_preservation(body["text"], res.optimized).to_dict()
        return res.to_dict()
    if path == "/slim":
        return core.slim(body["text"], body.get("query", ""), body.get("budget"), body.get("level", "max"),
                         body.get("keep_examples", 3), auto=0.0 if body.get("fill") else 0.4,
                         answer=body.get("answer", "")).to_dict()
    if path == "/context":
        return core.compress_context(body["text"], body.get("query", ""), body.get("budget"), body.get("ratio"),
                                     auto=0.0 if body.get("fill") else 0.4).to_dict()
    if path == "/tool-output":
        out = core.slim_tool_output(body["text"], body.get("max_items", 20), body.get("max_lines", 60), fmt=body.get("format", "auto"))
        return {"text": out, "tokens_before": core.estimate_tokens(body["text"]), "tokens_after": core.estimate_tokens(out)}
    if path == "/outline":
        out = core.code_outline(body["text"], body.get("query", ""))
        return {"text": out, "tokens_before": core.estimate_tokens(body["text"]), "tokens_after": core.estimate_tokens(out)}
    if path == "/scan":
        from dataclasses import asdict

        found = core.scan_project(body.get("folder", "."))
        return {"count": len(found), "prompts": [asdict(f) for f in found]}
    if path == "/check":
        return core.check_preservation(body["original"], body["optimized"]).to_dict()
    if path == "/analyze":
        r = core.analyze(body["text"], provider=body.get("provider", "other"))
        r["report_markdown"] = core.render_report(r, int(body.get("calls_per_day", 0)),
                                                  float(body.get("price_in", 0)), float(body.get("price_out", 0)))
        return r
    if path == "/guard":
        from .guard import Case, ab_test

        cases = [Case(c.get("input", ""), c.get("vars", {}), c.get("checks", {}), str(c.get("id", i)))
                 for i, c in enumerate(body["cases"])]
        rep = ab_test(body["original"], body["optimized"], cases, body.get("model"), body.get("judge"),
                      float(body.get("tolerance", 0.05)))
        return rep.to_dict(details=bool(body.get("details")))
    if path == "/auto":
        from .guard import Case, auto_optimize

        cases = [Case(c.get("input", ""), c.get("vars", {}), c.get("checks", {}), str(c.get("id", i)))
                 for i, c in enumerate(body.get("cases") or [])] or None
        r = auto_optimize(body["text"], cases, body.get("model"), body.get("judge"), body.get("rewrite_model"),
                          float(body.get("tolerance", 0.05)), use_llm=bool(body.get("use_llm", True)))
        return {"chosen": r.chosen, "prompt": r.prompt, "candidates": r.candidates, "guard": r.report}
    raise KeyError(path)


class Handler(BaseHTTPRequestHandler):
    server_version = "promptslim/" + core.__version__

    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        token = os.environ.get("PROMPTSLIM_API_TOKEN")
        return not token or self.headers.get("Authorization") == f"Bearer {token}"

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            return self._send(200, {"ok": True, "version": core.__version__})
        self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if not self._authorized():
            return self._send(401, {"error": "unauthorized"})
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_BODY:
            return self._send(413, {"error": "body too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            return self._send(200, handle(self.path, body))
        except KeyError as e:
            return self._send(404 if str(e).strip("'").startswith("/") else 400, {"error": f"missing or unknown: {e}"})
        except Exception as e:  # report, don't crash the server
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):  # quieter
        pass


def serve(host: str = "127.0.0.1", port: int = 8787) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"promptslim API on http://{host}:{port}")
    httpd.serve_forever()
