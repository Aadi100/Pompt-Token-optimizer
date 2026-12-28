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


def label(r, style):
    """Number the paragraphs like a RAG prompt does; returns (context, gold label)."""
    paras = r["context"].split("\n\n")
    if style == "inline":
        out = [f"[doc {i + 1}] {p}" for i, p in enumerate(paras)]
    elif style == "header":
        out = [f"Source {i + 1}: {r['title']}\n{p}" for i, p in enumerate(paras)]
    else:  # xml
        out = [f'<doc id="{i + 1}">\n{p}\n</doc>' for i, p in enumerate(paras)]
    g = r["gold_position"] + 1
    return "\n\n".join(out), {"inline": f"[doc {g}]", "header": f"Source {g}:", "xml": f'<doc id="{g}">'}[style]


def cites_right(ctx, answers, gold, style):
    """The answer sits under the gold paragraph's label (so a citation would be right)."""
    marks = {"inline": r"\[doc \d+\]", "header": r"Source \d+:", "xml": r'<doc id="\d+">'}[style]
    parts = re.split(f"({marks})", ctx)
    for i in range(1, len(parts) - 1, 2):
        if parts[i] == gold and has_answer(parts[i + 1], answers):
            return True
    return False


def run_labels(rows, budget, style, auto=0.4):
    kept = cite = before = after = 0
    for r in rows:
        ctx, gold = label(r, style)
        cr = compress_context(ctx, r["question"], budget=budget, auto=auto)
        before += cr.tokens_before
        after += cr.tokens_after
        kept += has_answer(cr.compressed, r["answers"])
        cite += cites_right(cr.compressed, r["answers"], gold, style)
    n = len(rows)
    return round(100 * kept / n, 1), round(100 * cite / n, 1), before / n, after / n


def run(rows, budget, auto=0.4):
    rng = random.Random(0)
    res = {"promptslim": 0, "first-N": 0, "random": 0}
    before = after = 0
    for r in rows:
        cr = compress_context(r["context"], r["question"], budget=budget, auto=auto)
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
    for auto in (0.0, 0.4):
        acc, b, a = run(rows, budget, auto)
        mode = "fill budget" if not auto else "stop early (default)"
        print(f"n={len(rows)} budget={budget} {mode}: tokens {b:.0f} -> {a:.0f} ({100*(b-a)/b:.0f}% cut); answer kept: {acc}")
    for style in ("inline", "header", "xml"):
        k, c, b, a = run_labels(rows, budget, style)
        print(f"  labelled ({style}): tokens {b:.0f} -> {a:.0f}; answer kept {k}%, answer under the right label {c}%")
