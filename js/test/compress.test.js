import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { optimize, compressContext, compressHistory, slimToolOutput, slim, codeOutline } from "../src/index.js";

const root = new URL("../../", import.meta.url).pathname;
const sample = readFileSync(root + "bench/data/squad_rag_sample.jsonl", "utf8").trim().split("\n").map((l) => JSON.parse(l));
const py = (code, input) => JSON.parse(execFileSync("python3", ["-c", "import json,sys; sys.path.insert(0,'python'); from promptslim.core import *\n" + code],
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

test("v0.8 features match python", () => {
  const r = sample[2];
  const paras = r.context.split("\n\n");
  const labelled = [
    paras.map((p, i) => `[doc ${i + 1}] ${p}`).join("\n\n"),
    paras.map((p, i) => `Source ${i + 1}: Wiki\n${p}`).join("\n\n"),
    paras.map((p, i) => `<doc id="${i + 1}">\n${p}\n</doc>`).join("\n\n"),
    "## Intro\nThe Rhine is long. It flows north to the sea.\n\nPricing:\nThe plan costs $10 per month and renews yearly.\n\n## Other\nNothing else matters here at all today.",
  ];
  const data = { users: Array.from({ length: 30 }, (_, i) => ({ id: i, name: `User ${i}`, role: i % 3 ? "member" : "admin", ok: i % 2 === 0, note: i === 4 ? "a, b" : "x" })), page: 1, meta: { next: null, tags: ["a", "b"] } };
  const msgs = [{ role: "user", content: "Check the build status please, it is important." }, { role: "tool", name: "build", content: "build 41 failed ".repeat(20) },
    { role: "assistant", content: "It failed, retrying now for you right away." }, { role: "tool", name: "build", content: "build 42 passed ".repeat(20) },
    { role: "user", content: "Check the build status please, it is important." }, { role: "assistant", content: "Build 42 passed." }];
  const pyCode = readFileSync(root + "python/promptslim/server.py", "utf8");
  const jsCode = readFileSync(root + "js/src/providers.js", "utf8");
  const codePrompt = "Fix the bug in the request handler.\n\nQuestion: Why does the handler crash on empty bodies?\n<code>\n" + pyCode + "\n</code>";
  const input = { labelled, q: r.question, data: JSON.stringify(data), msgs, pyCode, jsCode, codePrompt };
  const want = py(`a=json.load(sys.stdin)
out={"ctx":[compress_context(c,a["q"],budget=150).compressed for c in a["labelled"]],
 "ctx_fill":compress_context(a["labelled"][0],a["q"],budget=250,auto=0).compressed,
 "ctx_auto":compress_context(a["labelled"][0],a["q"],budget=250).compressed,
 "json":slim_tool_output(a["data"],max_items=8),"json_full":slim_tool_output(a["data"],max_items=100),
 "hist":compress_history(a["msgs"],"build status",budget=120,keep_last=3),
 "py":code_outline(a["pyCode"]),"pyq":code_outline(a["pyCode"],"handler body"),"js":code_outline(a["jsCode"]),
 "slim":slim(a["codePrompt"],budget=300).prompt}
print(json.dumps(out))`, input);
  labelled.forEach((c, i) => assert.equal(compressContext(c, { query: r.question, budget: 150 }).compressed, want.ctx[i], `labelled #${i}`));
  assert.equal(compressContext(labelled[0], { query: r.question, budget: 250, auto: 0 }).compressed, want.ctx_fill);
  assert.equal(compressContext(labelled[0], { query: r.question, budget: 250 }).compressed, want.ctx_auto);
  assert.equal(slimToolOutput(JSON.stringify(data), { maxItems: 8 }), want.json);
  assert.equal(slimToolOutput(JSON.stringify(data), { maxItems: 100 }), want.json_full);
  assert.deepEqual(compressHistory(msgs, { query: "build status", budget: 120, keepLast: 3 }), want.hist);
  assert.equal(codeOutline(pyCode), want.py);
  assert.equal(codeOutline(pyCode, "handler body"), want.pyq);
  assert.equal(codeOutline(jsCode), want.js);
  assert.equal(slim(codePrompt, { budget: 300 }).prompt, want.slim);
});

test("tables for real API JSON match python", () => {
  const nested = { items: Array.from({ length: 12 }, (_, i) => ({ id: i, owner: { login: `u${i}`, admin: i === 2 }, topics: i % 2 ? ["a", "b|c"] : ["x"], license: i === 5 ? null : { key: "mit" }, desc: i === 3 ? "" : `Repo ${i}, fast` })), total: 12 };
  const want = py("print(json.dumps([slim_tool_output(t, max_items=50) for t in json.load(sys.stdin)]))", [JSON.stringify(nested)]);
  assert.equal(slimToolOutput(JSON.stringify(nested), { maxItems: 50 }), want[0]);
});
