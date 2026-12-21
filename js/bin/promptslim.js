#!/usr/bin/env node
// promptslim CLI (JavaScript). Offline: count, optimize, check, analyze. Online: guard (needs a model).
import { readFileSync, writeFileSync } from "node:fs";
import { estimateTokens, optimize, checkPreservation, analyze, getProvider, abTest, llmRewrite, VERSION } from "../src/index.js";

const args = process.argv.slice(2);
const flag = (name, def) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : def; };
const has = (name) => args.includes(name);
const read = (p) => (p === "-" ? readFileSync(0, "utf8") : readFileSync(p, "utf8"));
const cmd = args[0];

const usage = `promptslim ${VERSION}
  promptslim count <file>
  promptslim optimize <file> [--level safe|aggressive] [--llm provider:model] [--out file] [--json]
  promptslim check <original> <optimized>
  promptslim analyze <file> [--provider anthropic|openai|gemini|other] [--json]
  promptslim guard <original> <optimized> --cases cases.jsonl --model provider:model [--judge provider:model]`;

async function main() {
  if (!cmd || cmd === "-h" || cmd === "--help") { console.log(usage); return 0; }
  if (cmd === "count") { console.log(estimateTokens(read(args[1]))); return 0; }
  if (cmd === "optimize") {
    const text = read(args[1]);
    const res = optimize(text, { level: flag("--level", "safe") });
    if (flag("--llm")) {
      res.optimized = await llmRewrite(res.optimized, getProvider(flag("--llm")));
      res.tokens_after = estimateTokens(res.optimized);
      res.check = checkPreservation(text, res.optimized);
    }
    if (flag("--out")) writeFileSync(flag("--out"), res.optimized);
    if (has("--json")) console.log(JSON.stringify(res, null, 2));
    else {
      if (!flag("--out")) console.log(res.optimized);
      const pct = res.tokens_before ? ((100 * (res.tokens_before - res.tokens_after)) / res.tokens_before).toFixed(1) : "0";
      console.error(`tokens (est.): ${res.tokens_before} -> ${res.tokens_after} (-${pct}%)`);
      console.error(`preservation check: ${res.check.passed ? "PASS" : "FAIL " + JSON.stringify(res.check.missing)}`);
      for (const w of res.check.warnings) console.error("  warning: " + w);
    }
    return res.check.passed ? 0 : 2;
  }
  if (cmd === "check") { const r = checkPreservation(read(args[1]), read(args[2])); console.log(JSON.stringify(r, null, 2)); return r.passed ? 0 : 2; }
  if (cmd === "analyze") {
    const r = analyze(read(args[1]), { provider: flag("--provider", "other") });
    if (has("--json")) console.log(JSON.stringify(r, null, 2));
    else {
      console.log(`~${r.tokens} tokens; safe rewrite ~${r.safe_optimized_tokens}; aggressive ~${r.aggressive_optimized_tokens}\n`);
      r.findings.forEach((f, i) => console.log(`${i + 1}. [${f.severity}] ${f.title}\n   ${f.detail}\n`));
    }
    return 0;
  }
  if (cmd === "guard") {
    const cases = read(flag("--cases")).split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
    const provider = getProvider(flag("--model"));
    const judge = flag("--judge") ? getProvider(flag("--judge")) : provider;
    const rep = await abTest(read(args[1]), read(args[2]), cases, { provider, judge, tolerance: Number(flag("--tolerance", "0.05")) });
    if (!has("--details")) delete rep.details;
    console.log(JSON.stringify(rep, null, 2));
    return rep.accepted ? 0 : 3;
  }
  console.error(usage);
  return 1;
}
main().then((c) => process.exit(c), (e) => { console.error(e.message); process.exit(1); });
