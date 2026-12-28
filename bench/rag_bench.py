"""Keyless quality test for context compression: does the compressed context still
contain the answer? Usage: python rag_bench.py items.jsonl [budget] [start:end]"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from promptslim.core import compress_context, estimate_tokens  # noqa: E402


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def has_answer(ctx, answers):
    c = norm(ctx)
    return any(norm(a) and norm(a) in c for a in answers)


def first_n(text, budget):
    words, out = text.split(), []
    for w in words:
        if estimate_tokens(" ".join(out + [w])) > budget:
            break
        out.append(w)
    return " ".join(out)


def random_sents(text, budget, rng):
    sents = re.split(r"(?<=[.!?])\s+", text)
    rng.shuffle(sents)
    out, used = [], 0
    for s in sents:
        c = estimate_tokens(s) + 1
        if used + c <= budget:
            out.append(s)
            used += c
    return " ".join(out)


def run(rows, budget):
    rng = random.Random(0)
    res = {"promptslim": 0, "first-N": 0, "random": 0}
    before = after = 0
    for r in rows:
        cr = compress_context(r["context"], r["question"], budget=budget)
        before += cr.tokens_before
        after += cr.tokens_after
        res["promptslim"] += has_answer(cr.compressed, r["answers"])
        res["first-N"] += has_answer(first_n(r["context"], budget), r["answers"])
        res["random"] += has_answer(random_sents(r["context"], budget, rng), r["answers"])
    n = len(rows)
    return {k: round(100 * v / n, 1) for k, v in res.items()}, before / n, after / n


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    if len(sys.argv) > 3:
        a, b = (int(x) if x else None for x in sys.argv[3].split(":"))
        rows = rows[a:b]
    acc, b, a = run(rows, budget)
    print(f"n={len(rows)} budget={budget}: tokens {b:.0f} -> {a:.0f} ({100*(b-a)/b:.0f}% cut); answer kept: {acc}")
