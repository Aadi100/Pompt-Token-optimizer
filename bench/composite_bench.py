"""Whole-prompt benchmark: a RAG system prompt (instructions + ~1,000 tokens of
documents + question) slimmed to a budget. Reports tokens before/after, whether the
answer survived, and whether every instruction survived (preservation check).
Usage: python composite_bench.py items.jsonl [budget] [start:end]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from promptslim.core import check_preservation, estimate_tokens, slim  # noqa: E402
from rag_bench import has_answer  # noqa: E402

TEMPLATE = (ROOT / "examples" / "rag_answer.txt").read_text()
AI_REWRITE = (ROOT / "examples" / "rewrites_max" / "rag_answer.txt").read_text()


def fill(t, r):
    return t.replace("{documents}", r["context"]).replace("{question}", r["question"]).replace("{user_id}", "u-1842")


def run(rows, budget):
    out = {}
    for name, tmpl in (("rules only", TEMPLATE), ("rules + AI instruction rewrite", AI_REWRITE)):
        b = a = kept = 0
        for r in rows:
            orig = fill(TEMPLATE, r)
            res = slim(fill(tmpl, r), query=r["question"], budget=budget)
            b += estimate_tokens(orig)
            a += res.tokens_after
            kept += has_answer(res.prompt, r["answers"])
        n = len(rows)
        out[name] = (b / n, a / n, 100 * kept / n)
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    if len(sys.argv) > 3:
        a, b = (int(x) if x else None for x in sys.argv[3].split(":"))
        rows = rows[a:b]
    instr_ok = check_preservation(TEMPLATE, AI_REWRITE).passed
    for name, (b, a, k) in run(rows, budget).items():
        print(f"budget {budget} | {name}: {b:.0f} -> {a:.0f} tokens ({100*(b-a)/b:.0f}% cut), answer kept {k:.0f}%")
    print(f"instruction preservation check on the AI rewrite: {'pass' if instr_ok else 'FAIL'}")
