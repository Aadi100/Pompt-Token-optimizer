"""Build a RAG-style benchmark from SQuAD 2.0 dev (CC BY-SA 4.0, Rajpurkar et al. 2018).

Each item: one question, its gold paragraph hidden among other paragraphs from the
same Wikipedia article (~1,000 tokens total), and the accepted answers.
Usage: python make_rag_set.py squad-dev-v2.0.json out.jsonl [N] [target_tokens]
Download: https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from promptslim.core import estimate_tokens  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
target = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
rng = random.Random(7)
data = json.load(open(src, encoding="utf-8"))["data"]
items = []
for art in data:
    paras = [p["context"] for p in art["paragraphs"]]
    for pi, p in enumerate(art["paragraphs"]):
        for qa in p["qas"]:
            if qa.get("is_impossible") or not qa["answers"]:
                continue
            items.append((art["title"], paras, pi, qa))
rng.shuffle(items)
rows, seen_q = [], set()
for title, paras, pi, qa in items:
    if len(rows) >= n or qa["question"] in seen_q:
        continue
    others = [i for i in range(len(paras)) if i != pi]
    rng.shuffle(others)
    chosen, tok = [pi], estimate_tokens(paras[pi])
    for i in others:
        if tok >= target:
            break
        chosen.append(i)
        tok += estimate_tokens(paras[i])
    if tok < target * 0.8:
        continue
    rng.shuffle(chosen)
    context = "\n\n".join(paras[i] for i in chosen)
    rows.append({"id": qa["id"], "title": title, "question": qa["question"], "context": context,
                 "answers": sorted({a["text"] for a in qa["answers"]}), "gold_position": chosen.index(pi)})
    seen_q.add(qa["question"])
with open(out, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} items to {out}")
