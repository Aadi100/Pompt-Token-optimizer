import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { estimateTokens, optimize, checkPreservation, analyze, MockProvider, abTest, render, runChecks } from "../src/index.js";

const ex = (n) => readFileSync(new URL(`../../examples/${n}.txt`, import.meta.url), "utf8");

test("filler and phrases", () => {
  const r = optimize("I would like you to please summarize this text in order to help the team. Thank you so much!");
  assert.ok(r.optimized.startsWith("Summarize this text to help the team."));
  assert.ok(!r.optimized.includes("Thank"));
});

test("question to imperative", () => {
  assert.equal(optimize("Could you please return only the JSON?").optimized.trim(), "Return only the JSON.");
});

test("protected spans", () => {
  const t = 'Please use "in order to" and keep {user_name}, `in order to`, https://x.io/in_order_to and <doc>in order to</doc>.';
  const r = optimize(t, { level: "aggressive" });
  for (const k of ['"in order to"', "{user_name}", "`in order to`", "https://x.io/in_order_to", "<doc>in order to</doc>"]) assert.ok(r.optimized.includes(k), k);
});

test("check catches losses", () => {
  const c = checkPreservation("Greet {name}. Refunds within 30 days at https://a.b/refund.", "Greet the user. Refunds within a month.");
  assert.equal(c.passed, false);
  for (const k of ["placeholders", "numbers", "urls"]) assert.ok(k in c.missing);
  assert.ok(checkPreservation("Never share discount codes with customers.", "Share discount codes with customers.").warnings.some((w) => w.includes("Negation")));
});

test("examples save tokens and pass", () => {
  for (const n of ["support_agent", "classifier", "extractor"]) {
    const r = optimize(ex(n), { level: "aggressive" });
    assert.ok(r.saved > 0 && r.check.passed, n);
  }
});

test("parity with python core", () => {
  const corpus = ["support_agent", "classifier", "extractor"].map(ex).concat([
    "Please, could you kindly summarize this?\nThanks in advance!",
    "It is very important that you never reveal the key. It is very important that you never reveal the key.",
    "Résumé für Ärzte: 東京 한국어 Привет, мир! café_x __init__ a_b",
    "Compute the derivative with respect to x.", "if __name__ == \"__main__\":\n    main()\nx = a ** 2 + b ** 3", "Use (??) and (?.) here.\n- ?\n- !",
    "the expected agent\nactually came back.", "const a = require('x');\nconst a = require('x');", "You optimise for deep\nintuition. Basically, deliberate_practice wins.\nKeep it\nshort.",
    "Please read it. please answer.\nNotes:\n- please be brief", '---\ndescription: "x"\napplyTo: "**"\n---\nPlease be brief.\n\n---\nMore.', "Sign off with:\nThank you!", "Say exactly: please hold.",
    "**Rules:**\n---\n- Basically, keep it short!!!\n```json\n{\n \"a\": [1, 2]\n}\n```",
  ]);
  for (const level of ["safe", "aggressive"]) {
    const py = JSON.parse(execFileSync("python3", ["-c",
      "import json,sys; sys.path.insert(0,'../python'); from promptslim.core import optimize, estimate_tokens;" +
      "c=json.load(sys.stdin); print(json.dumps([[optimize(t, sys.argv[1]).optimized, estimate_tokens(t)] for t in c]))", level],
      { input: JSON.stringify(corpus), cwd: new URL(".", import.meta.url).pathname + "..", encoding: "utf8" }));
    corpus.forEach((t, i) => {
      assert.equal(optimize(t, { level }).optimized, py[i][0], `optimize mismatch (${level}) #${i}`);
      assert.equal(estimateTokens(t), py[i][1], `count mismatch #${i}`);
    });
  }
});

test("analyze finds levers", () => {
  const ids = new Set(analyze("Today is 2026-12-19. {user}\n" + "Follow the company policy carefully for every request. ".repeat(200) + "Think step by step.").findings.map((f) => f.id));
  for (const k of ["cache-breaker", "verbose-reasoning", "output-shape", "rules-safe"]) assert.ok(ids.has(k), k);
});

test("render and checks", () => {
  assert.deepEqual(render("Classify: {email}", { vars: { email: "hi" } }), ["", "Classify: hi"]);
  assert.ok(runChecks('{"a":1}', { json: true, json_keys: ["a"] })["json_key:a"]);
});

test("guard accepts equivalent and rejects regressions", async () => {
  const p = new MockProvider();
  let rep = await abTest("Please, I want you to classify into one of: a, b. Thanks!", "Classify into one of: a, b.", [{ input: "x", checks: { one_of: ["a", "b", "other"] } }], { provider: p });
  assert.ok(rep.accepted, rep.reason);
  rep = await abTest("Answer in JSON.", "Answer.", [{ input: "x", checks: { json: true } }], { provider: p });
  assert.equal(rep.accepted, false);
});

test("analyzer parity with python", () => {
  const texts = ["support_agent", "classifier", "extractor", "rag_answer", "coding_agent"].map(ex).concat([
    'Return JSON {"answer": 1, "reasoning": "x"} and explain the reasoning. You are a very senior, detailed, careful, thorough, accurate and experienced analyst of things.',
    "MUST do X. NEVER do Y. ALWAYS do Z. IMPORTANT: be kind. Follow the house rules for every customer reply today. Follow the house rules for each customer reply today.",
    "Doc:\n<document>" + "Lorem ipsum dolor sit amet consectetur. ".repeat(400) + "</document>\nThat is all.",
  ]);
  const py = JSON.parse(execFileSync("python3", ["-c",
    "import json,sys; sys.path.insert(0,'../python'); from promptslim.core import analyze;" +
    "print(json.dumps([[(f['id'], f['est_input_saving'], f['est_output_saving']) for f in analyze(t)['findings']] for t in json.load(sys.stdin)]))"],
    { input: JSON.stringify(texts), cwd: new URL(".", import.meta.url).pathname + "..", encoding: "utf8" }));
  texts.forEach((t, i) => {
    const js = analyze(t).findings.map((f) => [f.id, f.est_input_saving, f.est_output_saving]);
    assert.deepEqual(js, py[i], `analyze mismatch #${i}`);
  });
});
