import json
from pathlib import Path

from promptslim.core import (code_outline, compact_json, compress_context, compress_history, estimate_tokens,
                             slim, slim_tool_output)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = [json.loads(l) for l in (ROOT / "bench" / "data" / "squad_rag_sample.jsonl").read_text().splitlines()]


def test_labels_survive_with_their_sentences():
    r = SAMPLE[0]
    paras = r["context"].split("\n\n")
    for style in ("[doc {n}] {p}", "Source {n}: Wiki\n{p}", '<doc id="{n}">\n{p}\n</doc>'):
        ctx = "\n\n".join(style.format(n=i + 1, p=p) for i, p in enumerate(paras))
        out = compress_context(ctx, r["question"], budget=150).compressed
        gold = r["gold_position"] + 1
        label = style.split("{p}")[0].format(n=gold).strip().split("\n")[0]
        assert label in out, (style, out[:300])
        if style.startswith("<doc"):
            assert out.count("<doc") == out.count("</doc>")


def test_auto_stops_early_but_keeps_answers():
    full = auto = kept = 0
    for r in SAMPLE:
        a = compress_context(r["context"], r["question"], budget=250, auto=0.0)
        b = compress_context(r["context"], r["question"], budget=250)
        full += a.tokens_after
        auto += b.tokens_after
        kept += any(x.lower() in b.compressed.lower() for x in r["answers"])
    assert auto < full * 0.75
    assert kept / len(SAMPLE) >= 0.93


def test_question_kept_word_for_word_and_fallback():
    p = "You must answer using the context.\n\nQuestion: What is the name of the river that flows through the city?\n<context>\n" + SAMPLE[0]["context"] + "\n</context>"
    r = slim(p, budget=200)
    assert "Question: What is the name of the river that flows through the city?" in r.prompt
    assert r.check["passed"]
    assert r.parts[0]["level"] in ("max", "aggressive", "safe", "none")


def test_compact_json_tables():
    data = {"users": [{"id": i, "name": f"User {i}", "role": "admin" if i % 3 == 0 else "member"} for i in range(30)], "page": 1}
    out = compact_json(data)
    assert out.startswith("users[30]{id,name,role}:")
    assert estimate_tokens(out) < estimate_tokens(json.dumps(data, separators=(",", ":"))) * 0.7
    assert compact_json({"a": {"b": [1, {"c": 2}]}}).startswith("{")  # nested data stays JSON when not smaller
    t = slim_tool_output(json.dumps(data), max_items=5)
    assert "...(+25 more)" in t and "users[5]{id,name,role}:" in t
    assert "\n" not in slim_tool_output(json.dumps(data), fmt="json")


def test_log_runs_keep_first_and_last():
    log = "\n".join(f"INFO step {i} done in {i}ms" for i in range(30)) + "\nERROR disk full"
    out = slim_tool_output(log)
    assert "INFO step 0 done" in out and "INFO step 29 done" in out and "(28 similar lines)" in out and "ERROR disk full" in out


def test_history_drops_repeats_and_superseded_tool_results():
    msgs = [{"role": "user", "content": "Check the build status please, it is important to me today."},
            {"role": "tool", "name": "build_status", "content": "build 41 failed: test_x " * 20},
            {"role": "assistant", "content": "The build failed on test_x, I will retry it now for you."},
            {"role": "tool", "name": "build_status", "content": "build 42 passed " * 20},
            {"role": "user", "content": "Check the build status please, it is important to me today."},
            {"role": "assistant", "content": "Build 42 passed."}]
    out = compress_history(msgs, "build status", budget=120, keep_last=3)
    assert sum(1 for m in out if m["role"] == "tool") == 1
    assert out[-1]["content"] == "Build 42 passed."
    assert sum(1 for m in out if m["content"].startswith("Check the build")) == 1


def test_code_outline():
    py = 'import os\n\nclass A:\n    """Thing doer. More text."""\n    def run(self, x):\n        """Run it."""\n        y = x * 2\n        return y\n\ndef helper(z):\n    total = 0\n    for i in z:\n        total += i\n    return total\n'
    o = code_outline(py)
    assert "class A:" in o and "def run(self, x):" in o and "def helper(z):" in o and "total += i" not in o
    assert "total += i" in code_outline(py, "total helper")
    js = "import x from 'y';\nexport function add(a, b) {\n  const s = a + b;\n  return s;\n}\nclass B {\n  go(n) {\n    return n + 1;\n  }\n}\n"
    oj = code_outline(js)
    assert "export function add(a, b) { ... }" in oj and "const s" not in oj and "import x" in oj
    code = (ROOT / "python" / "promptslim" / "core.py").read_text()
    assert estimate_tokens(code_outline(code)) < estimate_tokens(code) * 0.4
