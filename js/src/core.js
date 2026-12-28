// promptslim core for JavaScript/TypeScript. Port of python/promptslim/core.py.
// Zero dependencies; works in Node 18+, Deno, Bun and browsers.
import { RULE_DATA } from "./rules-data.js";

export const VERSION = RULE_DATA.version;

// ---------------------------------------------------------------------------
// Token estimation (heuristic; use a provider tokenizer for exact counts)

const TOKEN_PIECE = /[A-Za-z]+|\d+|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|\p{L}+|[^\s\p{L}\p{N}_]+|_+|\n/gu;

/** Heuristic token count calibrated against OpenAI's o200k_base (mean error ~3% on English prose/code). */
export function estimateTokens(text) {
  if (!text) return 0;
  let total = 0;
  for (const m of text.matchAll(TOKEN_PIECE)) {
    const p = m[0], c = p[0];
    if (p === "\n") total += 0.1;
    else if (/[A-Za-z]/.test(c)) total += 0.95 + 0.2 * Math.max(0, p.length - 6);
    else if (/[0-9]/.test(c)) total += Math.ceil(p.length / 3);
    else if (/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/.test(c)) total += 1;
    else if (/\p{L}/u.test(c)) total += Math.max(1, [...p].length / 2.5);
    else total += 1 + 0.1 * ([...p].length - 1);
  }
  return Math.round(total);
}

// ---------------------------------------------------------------------------
// Protected spans

const FENCE_SRC = "```[\\s\\S]*?```|~~~[\\s\\S]*?~~~";
const DATA_TAGS_SRC =
  "<(doc|document|documents|data|context|example|examples|input|output|quote|text|transcript|email|" +
  "article|code|sample|samples|reference|source|invoice|record|passage|query|question)\\b[^>]*>[\\s\\S]*?</\\1\\s*>";
const PROTECT_SRC = [
  "`[^`\\n]+`",
  "\\{\\{[^{}\\n]+\\}\\}",
  "\\$\\{[^}\\n]+\\}",
  "\\{[A-Za-z_][\\w.\\-]*\\}",
  "<<[^<>\\n]+>>",
  "\\[\\[[^\\[\\]\\n]+\\]\\]",
  "https?://[^\\s)\\]>\"']+",
  "[\\w.+-]+@[\\w-]+\\.[\\w.-]+",
  "</?[A-Za-z][\\w\\-]*(?:\\s[^<>\\n]*)?/?>",
  "\"[^\"\\n]{1,200}\"",
  "\u201c[^\u201d\\n]{1,200}\u201d",
].join("|");

function protect(text) {
  const saved = [];
  const keep = (g) => {
    saved.push(g);
    const sentenceStart = g.startsWith("---\n") || (g.startsWith("<") && g.endsWith(">") && !g.startsWith("<<"));
    const mark = sentenceStart ? "\x01" : "\x00";
    return `${mark}${saved.length - 1}${mark}`;
  };
  text = text.replace(/^---\n[\s\S]*?\n---(?:\n|$)/, keep); // YAML frontmatter
  text = text.replace(new RegExp(FENCE_SRC, "g"), keep);
  text = text.replace(new RegExp(DATA_TAGS_SRC, "gi"), keep);
  text = text.replace(new RegExp(PROTECT_SRC, "g"), keep);
  return [text, saved];
}

function restore(text, saved) {
  for (let i = 0; i < 3; i++) {
    const next = text.replace(/[\x00\x01](\d+)[\x00\x01]/g, (_, n) => saved[Number(n)]);
    if (next === text) break;
    text = next;
  }
  return text;
}

// re.subn equivalent
function sub(pattern, repl, text, flags = "") {
  let n = 0;
  const re = pattern instanceof RegExp ? pattern : new RegExp(pattern, "g" + flags);
  const out = text.replace(re, (...args) => {
    n++;
    if (typeof repl === "function") return repl(...args);
    return repl.replace(/\\(\d)/g, (_, d) => args[Number(d)] ?? "");
  });
  return [out, n];
}

function capAfter(text) {
  // Capitalize only where a removal (marked \x02) left a word starting a sentence; skip identifiers.
  text = text.replace(/(^|[.!?][ \t]+|[.!?:][ \t]*\n[ \t]*|\n[ \t]*\n[ \t]*|\x01|\n[ \t]*(?:[-*]|\d+[.)])[ \t]+)\x02[\x02 \t]*([a-z])(?=[a-z']*(?:[\s,.;:!?)]|$))/g,
    (_, a, b) => a + b.toUpperCase());
  return text.replace(/\x02/g, "");
}

// ---------------------------------------------------------------------------
// Rules

export function ruleWhitespace(text) {
  let n = 0, k;
  [text, k] = sub("[ \\t]+\\n", "\n", text); n += k;
  [text, k] = sub("\\n{3,}", "\n\n", text); n += k;
  [text, k] = sub("(?<=\\S)[ \\t]{2,}(?=\\S)", " ", text); n += k;
  [text, k] = sub("(?<=\\w) +([,.;:!?])(?=\\s|$)", "\\1", text); n += k;
  return [text.trim() + (text.endsWith("\n") ? "\n" : ""), n];
}

export function ruleFiller(text) {
  let n = 0, k;
  for (const pat of RULE_DATA.fillerSentences) {
    text = text.replace(new RegExp("(?:(?<=^)|(?<=[.!?\\n\\x01]))[ \\t]*" + pat + "[ \\t]*", "gi"), (m, ...rest) => {
      const offset = rest[rest.length - 2], whole = rest[rest.length - 1];
      // Text right after a colon is content to reproduce ("Sign off with:\nThank you!").
      if (whole.slice(0, offset).replace(/[ \t\n]+$/, "").endsWith(":")) return m;
      n++;
      return " ";
    });
  }
  [text, k] = sub(
    "(?:(?<=^)|(?<=[.!?\\n]\\s)|(?<=\\n)|(?<=\\x01))(?:could|can|would|will) you(?: please)?\\s+([a-z][^?\\n\\x00]*)\\?",
    (_m, g1) => "\x02" + g1 + ".", text, "i");
  n += k;
  for (const pat of RULE_DATA.fillerPrefixes) {
    [text, k] = sub("(?:(?<=^)|(?<=[.!?]\\s)|(?<=\\n)|(?<=\\x01)|(?<=\\x02)|(?<=\\n[-*] )|(?<=\\n\\d\\. ))" + pat, "\x02", text, "i"); n += k;
  }
  text = capAfter(text);
  if (n) {
    text = text.replace(/[ \t]{2,}/g, " ").replace(/[ \t]+\n/g, "\n").replace(/^\s+(?=\S)/, "");
  }
  return [text, n];
}

export function rulePhrases(text) {
  let n = 0, k;
  for (const [pat, repl] of RULE_DATA.phrases) {
    [text, k] = sub("\\b" + pat + "\\b", (m) => (/[A-Z]/.test(m[0]) ? repl[0].toUpperCase() + repl.slice(1) : repl), text, "i");
    n += k;
  }
  return [text, n];
}

export function ruleEmphasis(text) {
  let n = 0, k;
  [text, k] = sub("(?<=[A-Za-z)])!{2,}(?=\\s|$)", "!", text); n += k;
  [text, k] = sub("(?<=[A-Za-z)])\\?{2,}(?=\\s|$)", "?", text); n += k;
  [text, k] = sub("\\b(very|really|extremely|super)( \\1\\b)+", "\\1", text, "i"); n += k;
  [text, k] = sub("\\b(IMPORTANT|NOTE|CRITICAL|WARNING):\\s*\\1:", "\\1:", text); n += k;
  return [text, n];
}

function normSentence(s) {
  const key = s.toLowerCase().replace(/[^a-z0-9\x00]+/g, " ").trim();
  return key.replace(/^(?:(?:important|note|critical|warning|reminder|remember) )+/, "");
}

const SENT_SPLIT = /(?<=[.!?])[ \t]+(?=[A-Z\x00\x01"'(])/;

const CODE_LINE = /[;{}]\s*$|^\s{4,}\S|\b(?:def|const|let|var|import|return|function|class|if|elif|for|while)\b.*[:({=]|\w\(.*\)\s*$|^\s*[a-z_][\w-]*:\s/;

export function ruleDedupe(text) {
  const seen = new Set();
  let removed = 0;
  const outLines = [];
  for (const line of text.split("\n")) {
    if (CODE_LINE.test(line)) { outLines.push(line); continue; }
    const parts = line.split(SENT_SPLIT);
    const kept = [];
    for (const p of parts) {
      const key = normSentence(p);
      if (key.split(/\s+/).filter(Boolean).length >= 6) {
        if (seen.has(key)) { removed++; continue; }
        seen.add(key);
      }
      kept.push(p);
    }
    const newLine = kept.join(" ").replace(/\s+$/, "");
    if (line.trim() && !newLine.trim()) continue;
    outLines.push(kept.length ? newLine : line);
  }
  return [outLines.join("\n"), removed];
}

export function ruleIntensifiers(text) {
  let n;
  [text, n] = sub(RULE_DATA.intensifiers, "\x02", text, "i");
  return [capAfter(text), n];
}

export function ruleMarkdown(text) {
  let n = 0, k;
  [text, k] = sub("\\*\\*(?=\\S)([^*\\n]+?)(?<=\\S)\\*\\*", "\\1", text); n += k;
  [text, k] = sub("^[ \\t]*(?:-{3,}|\\*{3,}|_{3,}|={3,})[ \\t]*\\n", "", text, "m"); n += k;
  return [text, n];
}

function jsonCompact(body) {
  let out = "", inStr = false, esc = false;
  for (const ch of body) {
    if (inStr) {
      out += ch;
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
    } else if (ch === '"') { inStr = true; out += ch; }
    else if (!" \t\r\n".includes(ch)) out += ch;
  }
  return out;
}

export function ruleJsonMinify(text) {
  let n = 0;
  text = text.replace(/(```json[ \t]*\n)([\s\S]*?)\n?```/g, (m, open, body) => {
    try { JSON.parse(body); } catch { return m; }
    const small = jsonCompact(body);
    if (small.length < body.trim().length) { n++; return `${open}${small}\n\`\`\``; }
    return m;
  });
  return [text, n];
}

export function ruleGenericRole(text) {
  return sub(
    "(?:^|(?<=[.!?]\\s))you are (?:a |an )?(?:helpful |friendly |smart |useful )*(?:ai |artificial intelligence )?(?:assistant|chatbot|language model)\\.[ \\t]*",
    "", text, "im");
}

export function ruleTerse(text) {
  let n = 0, k;
  for (const [pat, repl] of RULE_DATA.terseSubs) {
    [text, k] = sub(pat, repl, text, "i"); n += k;
  }
  text = text.replace(/[ \t]{2,}/g, " ").replace(/(?<=\w) +([,.;:])/g, "$1");
  return [capAfter(text), n];
}

const ARTICLE = /(?<![\w'*_"\u201c-])(?:the|an|a)(?=[ \t]+[A-Za-z(\x00\x01])(?!\s+(?:few|little|lot|bit|number|couple|while|total|majority|minimum|maximum|max|min)\b)\s+/gi;

export function ruleArticles(text) {
  let n = 0;
  text = text.replace(ARTICLE, (m, offset, whole) => {
    n++;
    const before = whole.slice(Math.max(0, offset - 2), offset);
    return /[A-Z]/.test(m[0]) && (!before || "\n.!?:\x01".includes(before[before.length - 1]) || before.endsWith(". ")) ? "\x02" : "";
  });
  return [capAfter(text), n];
}

export const RULES = [
  { id: "filler", level: "safe", description: "Remove politeness, preambles and sign-offs", fn: ruleFiller },
  { id: "phrases", level: "safe", description: "Replace wordy phrases with short ones", fn: rulePhrases },
  { id: "emphasis", level: "safe", description: "Collapse repeated punctuation and doubled words", fn: ruleEmphasis },
  { id: "dedupe", level: "safe", description: "Remove repeated sentences and lines", fn: ruleDedupe },
  { id: "generic-role", level: "aggressive", description: "Drop information-free role lines", fn: ruleGenericRole },
  { id: "intensifiers", level: "aggressive", description: "Drop empty intensifiers (really, basically...)", fn: ruleIntensifiers },
  { id: "markdown", level: "aggressive", description: "Drop bold markers and horizontal rules", fn: ruleMarkdown },
  { id: "terse", level: "max", description: "Telegraphic instructions: imperative verbs, fewer connectors", fn: ruleTerse },
  { id: "articles", level: "max", description: "Drop a/an/the", fn: ruleArticles },
  { id: "whitespace", level: "safe", description: "Normalize spaces and blank lines", fn: ruleWhitespace },
];

const LEVELS = { safe: new Set(["safe"]), aggressive: new Set(["safe", "aggressive"]), max: new Set(["safe", "aggressive", "max"]) };

/**
 * Apply deterministic rules.
 * @param {string} text
 * @param {{level?: "safe"|"aggressive", counter?: (s: string) => number, skip?: string[]}} [opts]
 */
export function optimize(text, opts = {}) {
  const level = opts.level || "safe";
  const counter = opts.counter || estimateTokens;
  const skip = new Set(opts.skip || []);
  if (!LEVELS[level]) throw new Error("level must be safe, aggressive or max");
  let work = text.replace(/\r\n/g, "\n");
  const applied = {};
  if ((level === "aggressive" || level === "max") && !skip.has("json")) {
    let k; [work, k] = ruleJsonMinify(work);
    if (k) applied.json = k;
  }
  let saved; [work, saved] = protect(work);
  for (const rule of RULES) {
    if (!LEVELS[level].has(rule.level) || skip.has(rule.id)) continue;
    let k; [work, k] = rule.fn(work);
    if (k) applied[rule.id] = (applied[rule.id] || 0) + k;
  }
  const out = restore(work, saved);
  const before = counter(text), after = counter(out);
  return {
    original: text, optimized: out, level, tokens_before: before, tokens_after: after, applied,
    saved: before - after, saved_pct: before ? Math.round((1000 * (before - after)) / before) / 10 : 0,
    check: checkPreservation(text, out),
  };
}

// ---------------------------------------------------------------------------
// Preservation check

const MODAL = /\b(?:must|never|always|only|do not|don't|dont|not|no|avoid|unless|except|required?|forbidden|cannot|can't|shall|should)\b/i;
const NEG = /\b(?:never|not|no|don't|dont|avoid|cannot|can't|forbidden|without|except|unless)\b/i;
export const STOP_WORDS = new Set(("a an the and or of to in on at for with by from as is are be this that it its your you we our " +
  "will shall should must can may please if then than so do does " +
  "important note make sure order event very really basically actually above below listed provided following any just simply kindly would like want need should could them they their there which what when where who how into also always only").split(" "));

const extract = (src, text, flags = "g") => [...text.matchAll(new RegExp(src, flags))].map((m) => m[0]);
export function stemWord(w) { return stem(w); }

function stem(w) {
  for (const [suf, min] of [["ing", 6], ["ed", 5], ["es", 5], ["s", 4]]) {
    if (w.length >= min && w.endsWith(suf) && !w.endsWith("ss")) return w.slice(0, -suf.length);
  }
  return w;
}
const contentWords = (s) => new Set((s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP_WORDS.has(w) && w.length > 2).map(stem));
const ws = (s) => s.replace(/\s+/g, " ").trim();

function sentences(text) {
  const out = [];
  for (const line of text.split("\n")) {
    for (const p of line.split(/(?<=[.!?;])\s+/)) if (p.trim()) out.push(p.trim());
  }
  return out;
}

export function checkPreservation(original, optimized) {
  const missing = {};
  const need = (kind, items, hay, norm = (s) => s) => {
    const h = norm(hay);
    const lost = [...new Set(items.filter((i) => !h.includes(norm(i))))].sort();
    if (lost.length) missing[kind] = lost;
  };
  const fences = extract(FENCE_SRC, original);
  const optFences = extract(FENCE_SRC, optimized).join(" ");
  const lostCode = [];
  for (const f of fences) {
    const body = f.replace(/^(```|~~~)[^\n]*\n?|(```|~~~)$/g, "");
    if (ws(optimized).includes(ws(body))) continue;
    let found = false;
    try {
      const want = JSON.stringify(JSON.parse(body));
      for (const m of optFences.matchAll(/```json[ \t]*\n([\s\S]*?)\n?```/g)) {
        try { if (JSON.stringify(JSON.parse(m[1])) === want) { found = true; break; } } catch { /* not json */ }
      }
    } catch { /* not json */ }
    if (!found) lostCode.push(body.trim().slice(0, 80));
  }
  if (lostCode.length) missing.code = lostCode;

  const plain = original.replace(new RegExp(FENCE_SRC, "g"), " ");
  need("placeholders", extract("\\{\\{[^{}\\n]+\\}\\}|\\$\\{[^}\\n]+\\}|\\{[A-Za-z_][\\w.\\-]*\\}|<<[^<>\\n]+>>|\\[\\[[^\\[\\]\\n]+\\]\\]|%\\(\\w+\\)s", plain), optimized);
  need("urls", extract("https?://[^\\s)\\]>\"']+", plain), optimized);
  need("emails", extract("[\\w.+-]+@[\\w-]+\\.[\\w.-]+", plain), optimized);
  const tags = [...new Set(extract("</?[A-Za-z][\\w\\-]*", plain).map((t) => t.slice(1).replace(/^\//, "").replace(/[</>\s].*$/, "")))].sort();
  need("tags", tags, optimized);
  need("quoted", extract("\"[^\"\\n]{1,200}\"|\u201c[^\u201d\\n]{1,200}\u201d|`[^`\\n]+`", plain), optimized, ws);
  const noOrdinals = plain.replace(/\b(?:example|step|case|sample|rule|item|part|question)\s+\d+\b|^\s*\d+[.)]\s/gim, " ");
  need("numbers", extract("(?<![\\w.])\\d+(?:[.,:]\\d+)*%?", noOrdinals), optimized.replace(/```json[\s\S]*?```/g, " ") + " " + optimized);

  const warnings = [];
  const optWords = sentences(optimized.replace(new RegExp(FENCE_SRC, "g"), " ")).map((s) => [contentWords(s), NEG.test(s)]);
  const optAll = contentWords(optimized.replace(new RegExp(FENCE_SRC, "g"), " "));
  const seen = new Set();
  for (const s of sentences(plain)) {
    if (!MODAL.test(s)) continue;
    const cw = contentWords(s);
    if (cw.size < 2) continue;
    const key = [...cw].sort().join("|");
    if (seen.has(key)) continue;
    seen.add(key);
    let best = 0, bestNeg = false;
    for (const [ow, oneg] of optWords) {
      if (!ow.size) continue;
      let hit = 0;
      for (const w of cw) if (ow.has(w)) hit++;
      const recall = hit / cw.size;
      if (recall > best) { best = recall; bestNeg = oneg; }
    }
    if (best < 0.6) {
      const gone = [...cw].filter((w) => !optAll.has(w)).sort();
      const hint = gone.length ? ` (words not found anywhere: ${gone.slice(0, 6).join(", ")})` : " (reworded; words still present)";
      warnings.push(`Constraint may be lost or reworded: ${JSON.stringify(s.slice(0, 120))}${hint}`);
    }
    else if (NEG.test(s) && !bestNeg) warnings.push(`Negation may be lost: ${JSON.stringify(s.slice(0, 120))}`);
  }
  return { passed: Object.keys(missing).length === 0, missing, warnings };
}

// ---------------------------------------------------------------------------
// Analyzer (subset-compatible with the Python version; same finding ids)

export function analyze(text, { provider = "other", counter = estimateTokens, expectedOutputTokens } = {}) {
  const findings = [];
  const total = counter(text);
  const lower = text.toLowerCase();
  const safe = optimize(text, { level: "safe", counter });
  const aggr = optimize(text, { level: "aggressive", counter });
  const F = (o) => findings.push({ est_input_saving: 0, est_output_saving: 0, evidence: [], source: "", ...o });
  if (safe.saved > 0) {
    F({ id: "rules-safe", severity: safe.saved_pct >= 5 ? "medium" : "low",
      title: `Filler and repetition: about ${safe.saved} tokens (${Math.round(safe.saved_pct)}%) can go with safe rewrites`,
      detail: "Run optimize with level safe. Rules applied: " + Object.entries(safe.applied).map(([k, v]) => `${k} x${v}`).join(", "),
      est_input_saving: safe.saved });
  }
  if (aggr.saved > safe.saved) {
    F({ id: "rules-aggressive", severity: "low", title: `Aggressive rewrites save ${aggr.saved - safe.saved} more tokens`,
      detail: "Drops intensifiers, bold markers, rules and minifies JSON examples. Run the A/B guard.",
      est_input_saving: aggr.saved - safe.saved });
  }
  const sents = sentences(safe.optimized.replace(new RegExp(FENCE_SRC, "g"), " ")).filter((x) => contentWords(x).size >= 4);
  const near = [];
  for (let i = 0; i < sents.length; i++) {
    const a = contentWords(sents[i]);
    for (let j = i + 1; j < sents.length; j++) {
      const b = contentWords(sents[j]);
      let inter = 0;
      for (const w of a) if (b.has(w)) inter++;
      const jac = inter / (a.size + b.size - inter);
      if (jac >= 0.6 && jac < 1.0) near.push([sents[i], sents[j]]);
    }
  }
  if (near.length) {
    F({ id: "near-duplicates", severity: "medium", title: `${near.length} instruction(s) say nearly the same thing twice`,
      detail: "Merge each pair into one sentence. Restated rules cost tokens every call and rarely add compliance.",
      est_input_saving: near.reduce((acc, [, b]) => acc + counter(b), 0),
      evidence: near.slice(0, 5).map(([a, b]) => `${JSON.stringify(a.slice(0, 70))} ~ ${JSON.stringify(b.slice(0, 70))}`) });
  }
  const minCache = RULE_DATA.cacheMinTokens[provider] ?? 1024;
  const facts = RULE_DATA.cacheFacts[provider] ?? RULE_DATA.cacheFacts.other;
  const unfenced = text.replace(new RegExp(FENCE_SRC, "g"), (m) => " ".repeat(m.length));
  const dyn = [];
  for (const [pat, label] of RULE_DATA.dynamic) {
    for (const m of unfenced.matchAll(new RegExp(pat, "gi"))) {
      const frac = m.index / Math.max(1, text.length);
      if (frac < 0.8) dyn.push([label, text.slice(0, m.index).split("\n").length, frac]);
    }
  }
  if (dyn.length) {
    const ok = total >= minCache;
    const first = Math.min(...dyn.map((d) => d[2]));
    F({ id: "cache-breaker", severity: ok ? "high" : "medium", title: "Content that changes per request sits early in the prompt",
      detail: "Prompt caches match an exact prefix. Move dates, ids, template variables and user data to the end, after stable instructions. Provider notes: " + facts + ".",
      est_input_saving: ok ? Math.floor(total * (1 - first) * 0.9) : 0,
      evidence: dyn.slice(0, 6).map(([l, ln, f]) => `line ${ln}: ${l} at ${Math.round(f * 100)}% of the prompt`),
      source: "Anthropic, OpenAI and Gemini prompt-caching docs" });
  } else if (total >= minCache) {
    F({ id: "cache-enable", severity: "high", title: `Prompt is ~${total} tokens and looks stable: make sure prompt caching is on`,
      detail: "Provider notes: " + facts + ".", est_input_saving: Math.floor(total * 0.9), source: "Provider prompt-caching docs" });
  }
  if (!/\b(?:words?|sentences?|paragraphs?|bullets?|bullet points|lines?|characters|tokens|concise|brief|short|terse|max(?:imum)?|at most|no more than|limit|json|yaml|csv|format|schema|one word|only the|one of|exactly|only (?:output|return|respond|answer|reply|print)|respond with|reply with)\b/.test(lower)) {
    F({ id: "output-shape", severity: "high", title: "No output length or format is specified",
      detail: "Output tokens usually cost 4-5x input tokens. State the exact shape and length and show one short example. Don't rely on max_tokens: it truncates.",
      est_output_saving: Math.floor((expectedOutputTokens || 400) * 0.4) });
  }
  const vr = /step[- ]by[- ]step|explain your reasoning|show your (?:work|reasoning)|chain[- ]of[- ]thought|think out loud|reason through/.exec(lower);
  if (vr) {
    F({ id: "verbose-reasoning", severity: "medium", title: "Prompt asks for visible step-by-step reasoning",
      detail: "Use the model's reasoning/effort setting and ask only for the answer, or ask for terse drafts (Chain of Draft: as little as 7.6% of CoT tokens on its benchmarks).",
      est_output_saving: Math.floor((expectedOutputTokens || 600) * 0.5), source: "arXiv 2502.18600" });
  }
  const vm = /\b(?:in (?:great |full )?detail|detailed|comprehensive|thorough(?:ly)?|elaborate|as much detail|exhaustive|explain every)\b/.exec(lower);
  if (vm) {
    F({ id: "verbose-output", severity: "medium", title: `Prompt asks for long output ('${vm[0]}')`,
      detail: "Detail costs output tokens on every call. Ask for the detail the reader actually uses, with a length.",
      est_output_saving: Math.floor((expectedOutputTokens || 400) * 0.4), evidence: [`line ${text.slice(0, vm.index).split("\n").length}`] });
  }
  const qm = /\{\{?\s*(?:question|query|task|request)\s*\}?\}|^\s*(?:question|query)\s*:/im.exec(text);
  const dm = /<(?:documents?|context|data|sources?)\b|\{\{?\s*(?:documents?|context|sources?|data|chunks|passages)\s*\}?\}/i.exec(text);
  if (qm && dm && qm.index < dm.index) {
    F({ id: "question-first", severity: "medium", title: "The question comes before the documents",
      detail: "Put documents first and the question last.", source: "Lost in the Middle, TACL 2024",
      evidence: [`question at line ${text.slice(0, qm.index).split("\n").length}, documents at line ${text.slice(0, dm.index).split("\n").length}`] });
  }
  const toolRe = /^\s*[-*]?\s*`?[a-z_][a-z0-9_]*\([^)\n]*\)`?\s*:/;
  const toolLines = text.split("\n").filter((l) => toolRe.test(l));
  if (toolLines.length >= 2) {
    F({ id: "tool-recap", severity: "medium", title: `${toolLines.length} tools are described in the prompt text`,
      detail: "If these tools are also sent as tool definitions, delete this list: the model already gets them.",
      est_input_saving: counter(toolLines.join("\n")) });
  }
  if (/\bjson\b/.test(lower) && /reason|explanation|rationale|justif/.test(lower)) {
    const pos = (re) => { const m = re.exec(text); return m ? m.index : -1; };
    const rpos = pos(/"(?:reason\w*|explanation|rationale|thoughts?)"/), apos = pos(/"(?:answer|label|result|output|decision|verdict|score)"/);
    if (rpos > apos && apos >= 0) {
      F({ id: "json-order", severity: "medium", title: "JSON puts the answer before the reasoning",
        detail: "Put the reasoning field first, or drop it and use built-in reasoning (Let Me Speak Freely: answer-first JSON lowered reasoning accuracy).",
        source: "arXiv 2408.02442" });
    }
  }
  const ex = (text.match(/<example\b|^\s*(?:example|input)\s*\d*\s*:|^#+\s*example/gim) || []).length;
  if (ex > 3) {
    F({ id: "few-shot", severity: "medium", title: `${ex} examples in the prompt`,
      detail: "Keep the 2-3 most different examples and A/B test the cut.",
      est_input_saving: Math.floor(total / ex / 2) * (ex - 3) });
  }
  const pm = /you are (?:a|an) [^.\n]{60,}\./i.exec(text);
  if (pm) {
    F({ id: "persona", severity: "low", title: "Long role description",
      detail: "One short role line steers as well as a paragraph of adjectives. Keep only details that change answers.",
      est_input_saving: Math.max(0, counter(pm[0]) - 8), evidence: [pm[0].slice(0, 100)] });
  }
  const caps = text.match(/\b(?:MUST|NEVER|ALWAYS|IMPORTANT|CRITICAL|DO NOT)\b/g) || [];
  if (caps.length >= 4) {
    F({ id: "shouting", severity: "low", title: `${caps.length} all-caps emphasis words`,
      detail: "Heavy emphasis can make recent models over-apply a rule. Use calm wording and say why a rule matters.",
      est_input_saving: caps.length });
  }
  for (const m of text.matchAll(/```[\s\S]*?```|<(document|context|data)[^>]*>[\s\S]*?<\/\1>/g)) {
    const n = counter(m[0]);
    if (n > 2000) {
      F({ id: "big-context", severity: "medium", title: `A ${n}-token block of reference text is sent on every call`,
        detail: "Retrieve only the relevant part if most calls don't need it all; if every call needs it, keep it at the top so it caches.",
        est_input_saving: Math.floor(n * 0.6) });
      break;
    }
  }
  if (total > 3000) {
    const tail = lower.slice(Math.floor(lower.length * 0.85));
    if (!/\?|\b(?:answer|respond|return|output|task|question|instructions?)\b/.test(tail)) {
      F({ id: "placement", severity: "low", title: "Long prompt doesn't restate the task near the end",
        detail: "Put long documents first and the question or task last.", source: "Lost in the Middle, TACL 2024" });
    }
  }
  const simple = /\b(classify|categorize|label|extract|tag|detect language|translate|format|convert|rewrite|summarize|yes or no)\b/.exec(lower);
  const hard = /\b(prove|plan|debug|refactor|architect|multi-step|agent|tool|research|analy[sz]e deeply|write code|implement)\b/.test(lower);
  if (simple && !hard) {
    F({ id: "routing", severity: "medium", title: `Task looks simple ('${simple[0]}'): a smaller, cheaper model may do it as well`,
      detail: "Try a smaller model or lower effort on your test cases with the A/B guard; switch only if quality holds.", source: "RouteLLM, arXiv 2406.18665" });
  }
  const order = { high: 0, medium: 1, low: 2 };
  findings.sort((a, b) => order[a.severity] - order[b.severity] || (b.est_input_saving + 3 * b.est_output_saving) - (a.est_input_saving + 3 * a.est_output_saving));
  return { tokens: total, safe_optimized_tokens: safe.tokens_after, aggressive_optimized_tokens: aggr.tokens_after, findings };
}
