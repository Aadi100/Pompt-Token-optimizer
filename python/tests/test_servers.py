import asyncio
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from promptslim.server import Handler


def _post(port, path, body, token=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_rest(monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        st, r = _post(port, "/optimize", {"text": "Please summarize this in order to help."})
        assert st == 200 and r["saved"] > 0
        st, r = _post(port, "/analyze", {"text": "Classify this."})
        assert st == 200 and "report_markdown" in r
        st, r = _post(port, "/guard", {"original": "Please answer.", "optimized": "Answer.",
                                       "cases": [{"input": "x"}], "model": "mock"})
        assert st == 200 and r["accepted"]
        st, _ = _post(port, "/nope", {})
        assert st == 404
        monkeypatch.setenv("PROMPTSLIM_API_TOKEN", "t0k")
        assert _post(port, "/check", {"original": "a", "optimized": "a"})[0] == 401
        assert _post(port, "/check", {"original": "a", "optimized": "a"}, "t0k")[0] == 200
    finally:
        httpd.shutdown()


def test_mcp_tools():
    from promptslim.mcp_server import build

    srv = build()
    names = {t.name for t in asyncio.run(srv.list_tools())}
    assert {"optimize_prompt", "analyze_prompt", "check_preservation", "ab_test", "count_tokens", "scan_project", "slim_prompt", "compress_context", "slim_tool_output", "outline_code"} <= names
    out = asyncio.run(srv.call_tool("optimize_prompt", {"text": "Please, in order to win, play."}))
    assert "to win" in json.dumps(out, default=str)
