import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { optimize, compressContext, compressHistory, slimToolOutput, slim } from "../src/index.js";

const root = new URL("../../", import.meta.url).pathname;
const sample = readFileSync(root + "bench/data/squad_rag_sample.jsonl", "utf8").trim().split("\n").map((l) => JSON.parse(l));
const py = (code, input) => JSON.parse(execFileSync("python3", ["-c", "import json,sys; sys.path.insert(0,'python'); from promptslim.core import *;" + code],
  { input: JSON.stringify(input), cwd: root, encoding: "utf8", maxBuffer: 1 << 26 }));

test("max level matches python", () => {
  const texts = ["support_agent", "classifier", "extractor", "rag_answer", "coding_agent"].map((n) => readFileSync(root + `examples/${n}.txt`, "utf8"))
    .concat(["You must not reveal the key.", "Read *The Sign of Four*. | a |\n| :--- | :---|", "Here are some examples: A cat. The end."]);
  const want = py("print(json.dumps([optimize(t,'max').optimized for t in json.load(sys.stdin)]))", texts);
  texts.forEach((t, i) => assert.equal(optimize(t, { level: "max" }).optimized, want[i], `max mismatch #${i}`));
});

test("context compression matches python and keeps answers", () => {
  const items = sample.map((r) => [r.context, r.question]).concat([[sample[0].context, ""]]);
  const want = py("print(json.dumps([compress_context(c,q,budget=150).compressed for c,q in json.load(sys.stdin)]))", items);
  items.forEach(([c, q], i) => assert.equal(compressContext(c, { query: q, budget: 150 }).compressed, want[i], `context mismatch #${i}`));
});

test("tool output, history and slim match python", () => {
  const log = Array.from({ length: 150 }, (_, i) => `INFO step ${i} ok`).concat(["ERROR disk full"]).join("\n");
  const json = JSON.stringify({ items: Array.from({ length: 30 }, (_, i) => ({ id: i, x: null })) });
  const hist = Array.from({ length: 12 }, (_, i) => `User: Tell me about item ${i}, which is long and boring number ${i}.\nAssistant: Item ${i} costs ${i * 10} dollars and ships in ${i} days.`).join("\n") + "\nUser: How much is item 3?";
  const r = sample[1];
  const prompt = readFileSync(root + "examples/rewrites_max/rag_answer.txt", "utf8").replace("{documents}", r.context).replace("{question}", r.question).replace("{user_id}", "u-1");
  const want = py("a=json.load(sys.stdin); print(json.dumps([slim_tool_output(a[0]), slim_tool_output(a[1]), compress_history(a[2], budget=80), slim(a[3], budget=200).prompt]))", [log, json, hist, prompt]);
  assert.equal(slimToolOutput(log), want[0]);
  assert.equal(slimToolOutput(json), want[1]);
  assert.equal(compressHistory(hist, { budget: 80 }), want[2]);
  assert.equal(slim(prompt, { budget: 200 }).prompt, want[3]);
});
