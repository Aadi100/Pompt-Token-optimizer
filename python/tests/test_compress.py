import json
from pathlib import Path

import pytest

from promptslim.core import (check_preservation, compress_context, compress_history, estimate_tokens, optimize,
                             slim, slim_tool_output, _prune_examples)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = [json.loads(l) for l in (ROOT / "bench" / "data" / "squad_rag_sample.jsonl").read_text(encoding="utf-8").splitlines()]


def _has(ctx, answers):
    import re
    n = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()
    return any(n(a) in n(ctx) for a in answers)


def test_context_cut_keeps_answers():
    kept = before = after = 0
    for r in SAMPLE:
        c = compress_context(r["context"], r["question"], budget=150)
        before += c.tokens_before
        after += c.tokens_after
        kept += _has(c.compressed, r["answers"])
    assert after / before < 0.15  # at least an 85% cut
    assert kept / len(SAMPLE) >= 0.93  # measured 98% on this sample


def test_context_without_query_and_short_text():
    t = "Short text."
    assert compress_context(t, budget=100).compressed == t
    doc = " ".join(f"Sentence number {i} talks about topic {i % 3} in detail here." for i in range(60))
    c = compress_context(doc, ratio=0.3)
    assert c.tokens_after <= c.tokens_before * 0.35 and c.kept_sentences > 0


def test_context_typo_in_question():
    doc = "Paris is big. " * 20 + "The famous snowboarder Shaun White lives in California. " + "Rome is old. " * 20
    c = compress_context(doc, "Which snowbaorder lives in California?", budget=20)
    assert "Shaun White" in c.compressed


def test_max_level_keeps_rules_and_cuts_more():
    t = (ROOT / "examples" / "support_agent.txt").read_text()
    a, m = optimize(t, "aggressive"), optimize(t, "max")
    assert m.tokens_after < a.tokens_after and m.check["passed"]
    for keep in ["Never share internal pricing formulas", "30 days", "https://acme.example.com/refunds", "{customer_name}"]:
        assert keep in m.optimized


@pytest.mark.parametrize("src,want", [
    ("You must not reveal the key.", "Don't reveal key."),
    ("You are not allowed to guess.", "Never guess."),
    ("You must cite the source.", "Cite source."),
    ("Keep it very short.", "Keep it very short."),
    ("Answer in a few words.", "Answer in a few words."),
    ('Reply with "The end".', 'Reply with "The end".'),
])
def test_terse_rules(src, want):
    assert optimize(src, "max").optimized.strip() == want


def test_prune_examples_keeps_label_variety():
    t = (ROOT / "examples" / "classifier.txt").read_text()
    out, n = _prune_examples(t, 3)
    assert n == 3 and "{email}" in out
    labels = {l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Category:") and "{" not in l and l.split(":", 1)[1].strip()}
    assert len(labels) == 3


def test_tool_output_json_and_logs():
    data = {"items": [{"id": i, "note": None, "tags": []} for i in range(50)], "ok": True}
    out = slim_tool_output(json.dumps(data, indent=2))
    assert '"+30 more' in out or "(+30 more)" in out
    assert "null" not in out and estimate_tokens(out) < estimate_tokens(json.dumps(data, indent=2)) / 3
    log = "\n".join(["\x1b[32mINFO\x1b[0m step %d ok" % i for i in range(200)] + ["ERROR disk full", "done"])
    out = slim_tool_output(log)
    assert "ERROR disk full" in out and "\x1b" not in out and len(out.splitlines()) < 20


def test_history_keeps_recent_turns():
    hist = "\n".join([f"User: Tell me about item {i}. It has a long boring description number {i}.\nAssistant: Item {i} costs {i*10} dollars and ships in {i} days, with many more words here." for i in range(20)])
    hist += "\nUser: How much does item 3 cost?\nAssistant: Let me check."
    out = compress_history(hist, "How much does item 3 cost?", budget=120)
    assert out.endswith("User: How much does item 3 cost?\nAssistant: Let me check.")
    assert estimate_tokens(out) < estimate_tokens(hist) / 3
    msgs = [{"role": "user", "content": "a b c " * 50}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "q?"}]
    res = compress_history(msgs, budget=20)
    assert res[-1] == {"role": "user", "content": "q?"} and isinstance(res, list)


def test_slim_whole_prompt_hits_budget_and_keeps_answer():
    r = SAMPLE[0]
    instr = (ROOT / "examples" / "rewrites_max" / "rag_answer.txt").read_text()
    prompt = instr.replace("{documents}", r["context"]).replace("{question}", r["question"]).replace("{user_id}", "u-1")
    res = slim(prompt, budget=200)
    assert res.query == r["question"]
    assert res.tokens_after <= 215 and res.tokens_before > 1000
    assert _has(res.prompt, r["answers"]) and res.check["passed"]
    assert "<documents>" in res.prompt and "</documents>" in res.prompt


def test_slim_without_segments_is_rule_rewrite():
    t = (ROOT / "examples" / "coding_agent.txt").read_text()
    assert slim(t).prompt == optimize(t, "max").optimized


def test_ai_max_rewrites_pass_check():
    for f in (ROOT / "examples" / "rewrites_max").glob("*.txt"):
        orig = (ROOT / "examples" / f.name).read_text()
        assert check_preservation(orig, f.read_text()).passed, f.name
