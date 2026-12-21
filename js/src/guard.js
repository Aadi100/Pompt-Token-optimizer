// A/B quality guard and LLM rewrite. Same decision rule as the Python package.
import { checkPreservation, estimateTokens } from "./core.js";

export const REWRITE_SYSTEM = `You compress prompts for large language models. Rewrite the prompt so it uses as few tokens as possible while making the model behave exactly the same.

Keep, exactly: every instruction, constraint, condition and exception; every fact, name and number; every placeholder like {var} or {{var}}; tags like <doc>; code and JSON; quoted strings; the required output format; examples (shorten their wording only if their format and labels stay identical).
Remove: politeness, preambles, sign-offs, repeated or restated rules, hedges, filler words, explanations the model doesn't need, decorative formatting.
Prefer short imperative sentences and compact lists. Merge instructions that say the same thing. Keep the prompt's language and its order of sections unless moving changing content (dates, user data, placeholders) to the end is clearly safe.
Never add new instructions, never answer the prompt, never drop a "not"/"never"/"only".

Return only the rewritten prompt inside <optimized_prompt></optimized_prompt>.`;

export const JUDGE_SYSTEM = `You are a strict evaluator. Two responses (A and B) were produced for the same task. Decide which better follows the task instructions: correctness, completeness, required format, constraints and tone. Do not prefer the longer answer unless the instructions call for more detail. If they are equally good, say tie.

Reply with JSON only: {"winner": "A" | "B" | "tie", "reason": "<one sentence>"}`;

export async function llmRewrite(prompt, provider) {
  const out = await provider.complete(REWRITE_SYSTEM, `<prompt>\n${prompt}\n</prompt>`, Math.max(1024, estimateTokens(prompt) * 2));
  const m = /<optimized_prompt>\s*([\s\S]*?)\s*<\/optimized_prompt>/.exec(out.text);
  if (!m) throw new Error("rewrite model did not return <optimized_prompt> tags");
  return m[1].trim() + (prompt.endsWith("\n") ? "\n" : "");
}

export function render(prompt, c = {}, inputVar = "input") {
  const names = new Set([...prompt.matchAll(/\{\{?\s*([A-Za-z_][\w.\-]*)\s*\}?\}/g)].map((m) => m[1]));
  if (names.size) {
    const vals = { ...(c.vars || {}) };
    if (!(inputVar in vals)) vals[inputVar] = c.input || "";
    const filled = prompt.replace(/\{\{\s*([A-Za-z_][\w.\-]*)\s*\}\}|\{([A-Za-z_][\w.\-]*)\}/g, (m, a, b) => (vals[a || b] !== undefined ? String(vals[a || b]) : m));
    const extra = c.input && !names.has(inputVar) ? c.input : "";
    return ["", filled + (extra ? "\n\n" + extra : "")];
  }
  return [prompt, c.input || "(no input)"];
}

export function runChecks(text, checks = {}) {
  const r = {}, t = text.trim(), low = t.toLowerCase();
  for (const s of checks.contains || []) r[`contains:${s}`] = low.includes(s.toLowerCase());
  for (const s of checks.not_contains || []) r[`not_contains:${s}`] = !low.includes(s.toLowerCase());
  for (const p of checks.regex || []) r[`regex:${p}`] = new RegExp(p, "s").test(t);
  for (const p of checks.not_regex || []) r[`not_regex:${p}`] = !new RegExp(p, "s").test(t);
  if ("equals" in checks) r.equals = t.toLowerCase() === String(checks.equals).trim().toLowerCase();
  if ("one_of" in checks) r.one_of = checks.one_of.map((x) => String(x).toLowerCase()).includes(t.toLowerCase());
  if (checks.json || checks.json_keys) {
    let obj; let ok = true;
    try { obj = JSON.parse(t.replace(/^```(?:json)?\s*|\s*```$/g, "")); } catch { ok = false; }
    r.json = ok;
    for (const k of checks.json_keys || []) r[`json_key:${k}`] = ok && obj && typeof obj === "object" && k in obj;
  }
  const words = t.split(/\s+/).filter(Boolean).length;
  if ("max_words" in checks) r.max_words = words <= Number(checks.max_words);
  if ("min_words" in checks) r.min_words = words >= Number(checks.min_words);
  if ("max_chars" in checks) r.max_chars = t.length <= Number(checks.max_chars);
  return r;
}

async function judgeOnce(judge, task, input, a, b) {
  const user = `<task_instructions>\n${task}\n</task_instructions>\n<task_input>\n${input}\n</task_input>\n<response_A>\n${a}\n</response_A>\n<response_B>\n${b}\n</response_B>`;
  const out = (await judge.complete(JUDGE_SYSTEM, user, 300)).text;
  try { const w = String(JSON.parse(/\{[\s\S]*\}/.exec(out)[0]).winner).toUpperCase(); return w === "A" || w === "B" ? w : "tie"; }
  catch { return "tie"; }
}

/** Run both prompts on every case; accept only if quality holds and total tokens drop. */
export async function abTest(original, optimized, cases, { provider, judge, tolerance = 0.05, maxTokens = 1024 } = {}) {
  if (!cases?.length) throw new Error("the A/B guard needs at least one test case");
  judge = judge || provider;
  let wins = 0, ties = 0, losses = 0, pa = 0, pb = 0;
  const tok = { in_a: 0, in_b: 0, out_a: 0, out_b: 0 };
  const details = [];
  let flip = false;
  for (const c of cases) {
    const [sa, ua] = render(original, c), [sb, ub] = render(optimized, c);
    const ra = await provider.complete(sa, ua, maxTokens), rb = await provider.complete(sb, ub, maxTokens);
    tok.in_a += ra.input_tokens; tok.in_b += rb.input_tokens; tok.out_a += ra.output_tokens; tok.out_b += rb.output_tokens;
    const ca = runChecks(ra.text, c.checks), cb = runChecks(rb.text, c.checks);
    const nk = Object.keys(ca).length;
    if (nk) { pa += Object.values(ca).filter(Boolean).length / nk; pb += Object.values(cb).filter(Boolean).length / nk; }
    const task = sa || ua;
    flip = !flip; // alternate which slot goes first
    const v1 = await judgeOnce(judge, task, c.input || "", flip ? rb.text : ra.text, flip ? ra.text : rb.text);
    const v2 = await judgeOnce(judge, task, c.input || "", flip ? ra.text : rb.text, flip ? rb.text : ra.text);
    const who = (v, bIsA) => (v === "tie" ? "tie" : (v === "A") === bIsA ? "opt" : "orig");
    const w1 = who(v1, flip), w2 = who(v2, !flip);
    const verdict = w1 === w2 && w1 !== "tie" ? (w1 === "opt" ? "optimized" : "original") : "tie";
    if (verdict === "optimized") wins++; else if (verdict === "original") losses++; else ties++;
    details.push({ id: c.id, verdict, original_output: ra.text, optimized_output: rb.text, original_checks: ca, optimized_checks: cb });
  }
  const n = cases.length, winRate = (wins + 0.5 * ties) / n;
  const hasChecks = cases.some((c) => c.checks && Object.keys(c.checks).length);
  const cpa = hasChecks ? pa / n : 1, cpb = hasChecks ? pb / n : 1;
  const pres = checkPreservation(original, optimized);
  const reasons = [];
  if (cpb + 1e-9 < cpa) reasons.push(`checks regressed (${Math.round(cpb * 100)}% vs ${Math.round(cpa * 100)}%)`);
  if (winRate < 0.5 - tolerance) reasons.push(`judge preferred the original (optimized win rate ${Math.round(winRate * 100)}%)`);
  if (!pres.passed) reasons.push("preservation check failed: " + Object.keys(pres.missing).join(", "));
  if (tok.in_b + tok.out_b > tok.in_a + tok.out_a) reasons.push("optimized prompt used more total tokens on these cases");
  return {
    accepted: reasons.length === 0, reason: reasons.join("; ") || "quality held within tolerance and total tokens went down",
    cases: n, win_rate: winRate, wins, ties, losses, check_pass_original: cpa, check_pass_optimized: cpb,
    avg_input_tokens: { original: tok.in_a / n, optimized: tok.in_b / n },
    avg_output_tokens: { original: tok.out_a / n, optimized: tok.out_b / n }, preservation: pres, details,
  };
}
