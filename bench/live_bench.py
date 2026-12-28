"""Live quality check with your own model key (the key stays on your computer).

Sends the same SQuAD questions three ways and compares answers and tokens:
  original  - the full RAG prompt (instructions + ~1,000 tokens of documents)
  slim      - promptslim `slim` to a budget, with the telegraphic instruction rewrite
  slim+short / slim+terse - slim plus one answer-style line at the end (cuts output tokens)

Accuracy = the model's answer contains a gold answer (SQuAD normalisation).
Token counts come from the provider's own usage numbers.

Usage (pick any provider promptslim supports):
  export DEEPSEEK_API_KEY=...            # or ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
  python bench/live_bench.py --model deepseek:deepseek-chat --n 30 --budget 200
  python bench/live_bench.py --model mock --n 5   # dry run, no key, no cost
Cost: about n x 4 calls; with --n 30 and a cheap model this is a few cents.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "bench"))
from promptslim.core import ANSWER_STYLES, slim  # noqa: E402
from promptslim.providers import get_provider  # noqa: E402
from rag_bench import has_answer  # noqa: E402

ORIGINAL = (ROOT / "examples" / "rag_answer.txt").read_text()
REWRITE = (ROOT / "examples" / "rewrites_max" / "rag_answer.txt").read_text()


def fill(t, r):
    return t.replace("{documents}", r["context"]).replace("{question}", r["question"]).replace("{user_id}", "u-1842")


def variants(r, budget):
    slim_p = slim(fill(REWRITE, r), query=r["question"], budget=budget).prompt
    return {"original": fill(ORIGINAL, r), "slim": slim_p,
            "slim+short": slim_p.rstrip() + "\n" + ANSWER_STYLES["short"] + "\n",
            "slim+terse": slim_p.rstrip() + "\n" + ANSWER_STYLES["terse"] + "\n"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mock", help="provider:model, e.g. deepseek:deepseek-chat")
    ap.add_argument("--data", default=str(ROOT / "bench" / "data" / "squad_rag_sample.jsonl"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--budget", type=int, default=250)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--out", help="write every answer to this JSONL file")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][: a.n]
    prov = get_provider(a.model)
    stats = {k: {"in": 0, "out": 0, "ok": 0} for k in ("original", "slim", "slim+short", "slim+terse")}
    log = open(a.out, "w", encoding="utf-8") if a.out else None
    for i, r in enumerate(rows, 1):
        for name, prompt in variants(r, a.budget).items():
            c = prov.complete("", prompt, max_tokens=a.max_tokens)
            s = stats[name]
            s["in"] += c.input_tokens
            s["out"] += c.output_tokens
            s["ok"] += bool(has_answer(c.text, r["answers"]))
            if log:
                log.write(json.dumps({"i": i, "variant": name, "question": r["question"], "answers": r["answers"], "reply": c.text,
                                      "in": c.input_tokens, "out": c.output_tokens}) + "\n")
        print(f"\r{i}/{len(rows)} questions", end="", file=sys.stderr)
    print(file=sys.stderr)
    n = len(rows)
    base = stats["original"]
    print(f"model {prov.id}, {n} questions, budget {a.budget}\n")
    print(f"{'variant':<12}{'correct':>9}{'input/q':>10}{'output/q':>10}{'total/q':>10}{'vs original':>13}")
    for name, s in stats.items():
        tot, btot = s["in"] + s["out"], base["in"] + base["out"]
        print(f"{name:<12}{100 * s['ok'] / n:>8.0f}%{s['in'] / n:>10.0f}{s['out'] / n:>10.0f}{tot / n:>10.0f}{(tot - btot) / max(btot, 1) * 100:>+12.0f}%")
    print("\nAccept the slim prompt if its 'correct' is within ~3 points of original on 30+ questions.")
    if prov.name == "mock":
        print("(mock model: numbers only show the script works; run with a real model for quality.)")


if __name__ == "__main__":
    main()
