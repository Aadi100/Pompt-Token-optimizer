// Context, history, tool-output and whole-prompt compression. Port of the Python
// promptslim core (compress_context, compress_history, slim_tool_output, slim).
import { estimateTokens, optimize, checkPreservation, STOP_WORDS, stemWord } from "./core.js";

const FENCE = /```[\s\S]*?```|~~~[\s\S]*?~~~/;
const PROSE_SENT = /(?<=[.!?])["')\]]*\s+(?=["'(\[]?[A-Z0-9])/;
const ABBREV_END = /(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e|No|Fig|Inc|Ltd|Co|Gen|Gov|Lt|Col|Sgt|Mt|U\.S|U\.K)\.|\b[A-Z]\.)$/;
const Q_TYPE = [
  [/\b(?:when|what year|which year|what date|how long ago|what century|what decade)\b/i,
    /\b(?:1\d{3}|20\d{2}|\d{1,2}(?:st|nd|rd|th)|century|centuries|decade|year|years|BC|AD|BCE|CE|January|February|March|April|May|June|July|August|September|October|November|December)\b/],
  [/\b(?:how many|how much|what percentage|what percent|how far|how large|how big|how tall|how old|what number|what amount)\b/i,
    /\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|percent)\b/i],
  [/\b(?:who|whom|whose)\b/i, /\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b/],
  [/\bwhere\b/i, /\b(?:in|at|near|from)\s+[A-Z][a-z]+/],
];

function splitSentences(par) {
  const out = [];
  for (const piece of par.trim().split(PROSE_SENT)) {
    if (out.length && ABBREV_END.test(out[out.length - 1])) out[out.length - 1] += " " + piece;
    else out.push(piece);
  }
  return out.filter((x) => x.trim());
}

const terms = (s) => (s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP_WORDS.has(w) && w.length > 1).map(stemWord);

function oneEdit(a, b) {
  if (a === b) return true;
  if (Math.abs(a.length - b.length) > 1) return false;
  if (a.length === b.length) {
    const d = [];
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d.push(i);
    return d.length === 1 || (d.length === 2 && d[1] === d[0] + 1 && a[d[0]] === b[d[1]] && a[d[1]] === b[d[0]]);
  }
  if (a.length > b.length) [a, b] = [b, a];
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  return a.slice(i) === b.slice(i + 1);
}

/** Keep only the sentences a question needs (or the most informative ones without a question). */
const LABEL_BODY = String.raw`\[[^\]\n]{1,40}\]\s*:?[^.!?\n]{0,60}|<[A-Za-z][\w-]*(?:\s[^>\n]*)?>|(?:doc(?:ument)?|source|passage|article|chunk|result|context|reference|snippet)\s*#?\s*\d+\b[^.!?\n]{0,60}`;
const ANCHOR_LABEL = new RegExp(String.raw`^\s*(?:` + LABEL_BODY + String.raw`)\s*$`, "i");
const ANCHOR_LINE = new RegExp(String.raw`^\s*(?:#{1,6}\s+\S.*|[A-Z][^.!?\n]{0,70}:|` + LABEL_BODY + String.raw`)\s*$`, "i");
const ANCHOR_INLINE = /^\s*(?:\[[^\]\n]{1,30}\]|(?:doc(?:ument)?|source|passage|chunk|result)\s*#?\s*\d+\s*[:.)\]-])\s*/i;

export function compressContext(text, { query = "", budget, ratio, counter = estimateTokens, keepOrder = true, auto = 0.4 } = {}) {
  const before = counter(text);
  if (budget == null) budget = Math.max(1, Math.floor(before * (ratio ?? 0.5)));
  if (before <= budget) return { compressed: text, tokens_before: before, tokens_after: before, kept_sentences: 0, total_sentences: 0 };
  const paras = text.trim().split(/\n\s*\n/);
  const units = [];
  const anchorOf = new Map(), anchorTerms = new Map();
  let currentAnchor = "";
  paras.forEach((par0, pi) => {
    let lines = par0.split("\n");
    let own = "";
    if (lines.length && ANCHOR_LINE.test(lines[0]) && lines[0].trim().split(/\s+/).length <= 15 && (lines.length > 1 || ANCHOR_LABEL.test(lines[0]))) {
      own = lines[0].trim(); lines = lines.slice(1);
    } else if (lines.length) {
      const m = lines[0].match(ANCHOR_INLINE);
      if (m && lines[0].length > m[0].length + 10) { own = m[0].trim(); lines[0] = lines[0].slice(m[0].length); }
    }
    while (lines.length && /^\s*<\/[\w-]+>\s*$/.test(lines[lines.length - 1])) lines = lines.slice(0, -1);
    if (own) currentAnchor = own;
    else if (/^\s*<[\w-]+/.test(currentAnchor) && /<\/[\w-]+>\s*$/.test(pi ? paras[pi - 1] : "")) currentAnchor = "";
    anchorOf.set(pi, currentAnchor);
    anchorTerms.set(pi, terms(currentAnchor));
    if (!lines.length) return;
    const par = lines.join("\n");
    if (FENCE.test(par) || /^\s*\|.*\|\s*$/m.test(par)) { units.push([pi, 0, par]); return; }
    let si = 0;
    for (const line of lines) {
      const parts = line.length > 80 ? splitSentences(line) : [line];
      for (const sent of parts) if (sent.trim()) units.push([pi, si++, sent.trim()]);
    }
  });
  const n = units.length;
  const toks = units.map((u) => terms(u[2]));
  const df = new Map();
  for (const t of toks) for (const w of new Set(t)) df.set(w, (df.get(w) || 0) + 1);
  const idf = new Map([...df].map(([w, c]) => [w, Math.log(1 + (n - c + 0.5) / (c + 0.5))]));
  const avgdl = toks.reduce((a, t) => a + t.length, 0) / Math.max(1, n);
  const qset = new Set(terms(query));
  for (const w of [...qset]) {
    if (df.has(w) || w.length < 5) continue;
    for (const v of df.keys()) if (Math.abs(v.length - w.length) <= 2 && (v.slice(0, 5) === w.slice(0, 5) || oneEdit(v, w))) qset.add(v);
  }
  const cues = Q_TYPE.filter(([q]) => query && q.test(query)).map(([, c]) => c);
  const paraTerms = new Map();
  units.forEach(([pi], i) => { if (!paraTerms.has(pi)) paraTerms.set(pi, new Set(anchorTerms.get(pi) || [])); for (const w of toks[i]) paraTerms.get(pi).add(w); });
  const paraScore = new Map();
  for (const [pi, ts] of paraTerms) { let sc = 0; if (qset.size) for (const w of qset) if (ts.has(w)) sc += idf.get(w) || 0; paraScore.set(pi, sc); }
  const topPara = Math.max(0, ...paraScore.values());
  const scores = units.map(([pi, si, sent], i) => {
    const t = toks[i];
    const tf = new Map();
    for (const w of t) tf.set(w, (tf.get(w) || 0) + 1);
    let sc;
    if (qset.size) {
      const k1 = 1.2, b = 0.75, dl = t.length || 1;
      sc = 0;
      for (const w of qset) if (tf.has(w)) { const f = tf.get(w); sc += (idf.get(w) || 0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl)); }
      if (cues.length && sc > 0) sc *= 1 + 0.35 * cues.filter((c) => c.test(sent)).length;
      if (topPara > 0) sc += 0.6 * paraScore.get(pi) / topPara * (sc > 0 ? 1 : 0.4);
    } else {
      const uniq = new Set(t);
      sc = 0;
      for (const w of uniq) sc += idf.get(w) || 0;
      sc /= Math.sqrt(uniq.size + 1);
      sc += 0.3 * (sent.match(/\d/g) || []).length ** 0.5 + 0.2 * (sent.match(/\b[A-Z][a-z]+/g) || []).length ** 0.5;
      if (si === 0) sc *= 1.15;
    }
    return sc;
  });
  if (qset.size && n > 1) {
    const base = [...scores];
    for (let i = 0; i < n; i++) {
      const nb = [i - 1, i + 1].filter((j) => j >= 0 && j < n && units[j][0] === units[i][0]).map((j) => base[j]);
      if (nb.length) scores[i] += 0.25 * Math.max(...nb);
    }
  }
  const cost = units.map((u) => counter(u[2]) + 1);
  const anchorCost = new Map([...new Set(anchorOf.values())].filter(Boolean).map((a) => [a, counter(a) + 1]));
  const order = [...Array(n).keys()].sort((a, b) => scores[b] - scores[a] || a - b);
  const chosen = [], keptTerms = [], paid = new Set(), covered = new Set();
  let used = 0;
  let qWeight = 0;
  for (const w of qset) qWeight += idf.get(w) || 0;
  qWeight = qWeight || 1;
  const top = order.length ? scores[order[0]] : 0;
  for (const i of order) {
    const a = anchorOf.get(units[i][0]) || "";
    const extra = a && !paid.has(a) ? anchorCost.get(a) || 0 : 0;
    if (used + cost[i] + extra > budget) continue;
    const t = new Set(toks[i]);
    if (t.size && keptTerms.some((k) => { let c = 0; for (const w of t) if (k.has(w)) c++; return c / t.size > 0.85; })) continue;
    if (auto && chosen.length >= 2 && qset.size) {
      let cov = 0;
      for (const w of qset) if (covered.has(w)) cov += idf.get(w) || 0;
      if (cov / qWeight >= 0.8 && scores[i] < auto * top) break;
    }
    chosen.push(i); used += cost[i] + extra;
    if (extra) paid.add(a);
    keptTerms.push(t);
    for (const w of t) covered.add(w);
    for (const w of anchorTerms.get(units[i][0]) || []) covered.add(w);
    if (used >= budget) break;
  }
  if (!chosen.length) {
    const cut = [];
    for (const w of units[order[0]][2].split(/\s+/)) { if (counter([...cut, w].join(" ")) > budget) break; cut.push(w); }
    const c = cut.join(" ");
    return { compressed: c, tokens_before: before, tokens_after: counter(c), kept_sentences: 1, total_sentences: n };
  }
  if (keepOrder) chosen.sort((a, b) => a - b);
  const outLines = [];
  let cur = [], lastPi = null, lastAnchor = "", openTag = "";
  const flush = () => { if (cur.length) { outLines.push(cur.join(" ")); cur = []; } };
  for (const i of chosen) {
    const pi = units[i][0];
    const a = anchorOf.get(pi) || "";
    if (pi !== lastPi) {
      flush();
      if (a !== lastAnchor) {
        if (openTag) { outLines.push(`</${openTag}>`); openTag = ""; }
        if (a) {
          outLines.push(a);
          const m = a.match(/^\s*<([\w-]+)/);
          openTag = m && !a.trimEnd().endsWith("/>") ? m[1] : "";
        }
        lastAnchor = a;
      }
      lastPi = pi;
    }
    cur.push(units[i][2]);
  }
  flush();
  if (openTag) outLines.push(`</${openTag}>`);
  const compressed = outLines.join("\n");
  return { compressed, tokens_before: before, tokens_after: counter(compressed), kept_sentences: chosen.length, total_sentences: n };
}

function pruneJson(obj, maxItems) {
  if (Array.isArray(obj)) {
    const items = obj.slice(0, maxItems).map((v) => pruneJson(v, maxItems));
    if (obj.length > maxItems) items.push(`...(+${obj.length - maxItems} more)`);
    return items;
  }
  if (obj && typeof obj === "object") {
    const out = {};
    for (const [k, v] of Object.entries(obj)) {
      if (v === null || v === "" || (Array.isArray(v) && !v.length) || (v && typeof v === "object" && !Array.isArray(v) && !Object.keys(v).length)) continue;
      out[k] = pruneJson(v, maxItems);
    }
    return out;
  }
  return obj;
}

class ListCell extends Array {}
function scalar(v) {
  if (v instanceof ListCell) {
    const joined = [...v].map(scalar).join("|");
    return !v.length || v.some((z) => String(z).includes("|")) ? pyJson(joined) : joined;
  }
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return pyNum(v);
  const s = String(v);
  if (s === "" || /[,\n"]|^\s|\s$|^(?:true|false|null|-?\d[\d.eE+-]*)$/.test(s)) return pyJson(s);
  return s;
}
// JSON.stringify that matches Python's json.dumps(ensure_ascii=False, separators=(",", ":")).
const pyNum = (v) => (Number.isInteger(v) ? String(v) : String(v).replace(/^(-?\d+)$/, "$1.0"));
function pyJson(v) {
  if (v === null || v === undefined) return "null";
  if (typeof v === "number") return pyNum(v);
  if (typeof v === "string" || typeof v === "boolean") return JSON.stringify(v);
  if (Array.isArray(v)) return "[" + v.map(pyJson).join(",") + "]";
  return "{" + Object.entries(v).map(([k, x]) => JSON.stringify(k) + ":" + pyJson(x)).join(",") + "}";
}
const isObj = (x) => x && typeof x === "object" && !Array.isArray(x);
const isNested = (z) => z !== null && typeof z === "object";
function flatRow(x) {
  const out = new Map();
  for (const [k, y] of Object.entries(x)) {
    if (isObj(y)) {
      for (const [k2, z] of Object.entries(y)) { if (isNested(z)) return null; out.set(`${k}.${k2}`, z); }
    } else if (Array.isArray(y)) {
      if (y.some(isNested)) return null;
      out.set(k, ListCell.from(y));
    } else out.set(k, y);
  }
  return out;
}
function tableCols(v) {
  if (!Array.isArray(v) || v.length < 2 || !v.every((x) => isObj(x) && Object.keys(x).length)) return null;
  const rows = v.map(flatRow);
  if (rows.some((r) => r === null)) return null;
  const cols = [];
  for (const r of rows) for (const k of r.keys()) if (!cols.includes(k)) cols.push(k);
  if (rows.some((r) => r.size < 0.8 * cols.length)) return null;
  return [cols, rows];
}
function encodeCompact(v, key = "", indent = 0) {
  const pad = "  ".repeat(indent);
  const head = key ? pad + key : pad;
  const more = Array.isArray(v) && v.length && typeof v[v.length - 1] === "string" && v[v.length - 1].startsWith("...(+") ? v[v.length - 1] : null;
  if (more !== null && tableCols(v.slice(0, -1))) return [...encodeCompact(v.slice(0, -1), key, indent), pad + "  " + more];
  const tc = tableCols(v);
  if (tc) {
    const [cols, rows] = tc;
    return [`${head}[${v.length}]{${cols.join(",")}}:`, ...rows.map((r) => pad + "  " + cols.map((c) => (r.has(c) ? scalar(r.get(c)) : "")).join(","))];
  }
  if (Array.isArray(v) && v.every((x) => !(x && typeof x === "object"))) return [`${head}[${v.length}]: ` + v.map(scalar).join(",")];
  if (isObj(v)) {
    const lines = key ? [`${head}:`] : [];
    for (const [k, x] of Object.entries(v)) {
      if (x && typeof x === "object") lines.push(...encodeCompact(x, String(k), indent + (key ? 1 : 0)));
      else lines.push(`${pad}${key ? "  " : ""}${k}: ${scalar(x)}`);
    }
    return lines;
  }
  if (Array.isArray(v)) {
    const lines = key ? [`${head}[${v.length}]:`] : [`[${v.length}]:`];
    for (const x of v) {
      const sub = x && typeof x === "object" ? encodeCompact(x, "", indent + 2) : [scalar(x)];
      if (sub.length) sub[0] = pad + "  - " + sub[0].trim();
      lines.push(...sub);
    }
    return lines;
  }
  return [key ? `${head}: ${scalar(v)}` : pad + scalar(v)];
}

/** The smaller of minified JSON and the table form, by token count. */
export function compactJson(obj, counter = estimateTokens) {
  const mini = pyJson(obj);
  let table;
  try { table = encodeCompact(obj).join("\n"); } catch { return mini; }
  return counter(table) < counter(mini) * 0.95 ? table : mini;
}

/** Shrink JSON, logs or command output before it goes into a prompt. */
export function slimToolOutput(text, { maxItems = 20, maxLines = 60, fmt = "auto", counter = estimateTokens } = {}) {
  const raw = text.trim();
  let parsed, ok = false;
  try { parsed = JSON.parse(raw); ok = true; } catch { /* not JSON */ }
  if (ok) {
    const obj = pruneJson(parsed, maxItems);
    return fmt === "json" ? pyJson(obj) : compactJson(obj, counter);
  }
  const lines = raw.split(/\r?\n/).map((l) => l.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").replace(/\s+$/, ""));
  let folded = [], run = [], prev = null;
  const closeRun = () => {
    if (run.length >= 3) { folded.push(`  ...(${run.length - 2} similar lines)`); folded.push(run[run.length - 1]); }
    else if (run.length === 2) folded.push(run[1]);
  };
  for (const line of lines) {
    const key = line.trim().replace(/\d+/g, "#");
    if (key === prev) { run.push(line); continue; }
    closeRun();
    folded.push(line); run = [line]; prev = key;
  }
  closeRun();
  folded = folded.filter((l) => l.trim());
  if (folded.length <= maxLines) return folded.join("\n");
  const third = Math.floor(maxLines / 3);
  const important = /\b(?:error|exception|fail(?:ed|ure)?|fatal|panic|warn(?:ing)?|traceback|assert)\b/i;
  const head = folded.slice(0, third), tail = folded.slice(-third);
  const middle = folded.slice(third, -third).filter((l) => important.test(l)).slice(0, third);
  const skipped = folded.length - head.length - tail.length - middle.length;
  return [...head, ...middle, `...(${skipped} lines skipped)`, ...tail].join("\n");
}

/** Keep the last turns word for word; reduce older turns to what relates to the question. */
export function compressHistory(history, { query = "", budget, keepLast = 2, counter = estimateTokens } = {}) {
  const asText = typeof history === "string";
  let msgs;
  if (asText) {
    const parts = history.trim().split(/^(user|human|customer|assistant|ai|bot|agent|system)\s*:\s*/im);
    msgs = [];
    if (parts[0].trim()) msgs.push({ role: "note", content: parts[0].trim() });
    for (let i = 1; i < parts.length - 1; i += 2) msgs.push({ role: parts[i], content: parts[i + 1].trim() });
  } else msgs = history.map((m) => ({ ...m }));
  const total = msgs.reduce((a, m) => a + counter(m.content), 0);
  if (budget == null) budget = Math.floor(total / 2);
  if (total <= budget || msgs.length <= keepLast) return history;
  const recent = msgs.slice(-keepLast);
  let older = msgs.slice(0, -keepLast);
  // Drop older messages repeated later word for word, and older tool results superseded by a later call.
  const later = new Set(), toolSeen = new Set(), keptOlder = [];
  const all = [...older, ...recent];
  for (let i = all.length - 1; i >= 0; i--) {
    const m = all[i], c = m.content.trim();
    const tkey = m.role === "tool" || m.role === "function" ? m.name || m.tool_call_id_name || c.split("\n", 1)[0].slice(0, 80) : null;
    if (i >= older.length) { later.add(c); if (tkey) toolSeen.add(tkey); continue; }
    if (later.has(c) || (tkey && toolSeen.has(tkey))) continue;
    later.add(c);
    if (tkey) toolSeen.add(tkey);
    keptOlder.push(m);
  }
  older = keptOlder.reverse();
  const left = Math.max(0, budget - recent.reduce((a, m) => a + counter(m.content), 0));
  const olderTotal = older.reduce((a, m) => a + counter(m.content), 0) || 1;
  const out = [];
  for (const m of older) {
    const share = Math.floor(left * counter(m.content) / olderTotal);
    if (share < 8) continue;
    out.push({ role: m.role, content: compressContext(m.content, { query: query || recent[recent.length - 1].content, budget: share, counter }).compressed });
  }
  out.push(...recent);
  return asText ? out.map((m) => (m.role !== "note" ? `${m.role}: ` : "") + m.content).join("\n") : out;
}

const PY_DEF = /^(\s*)(?:async\s+def|def|class)\s+\w+/;
const BRACE_DEF = new RegExp(
  String.raw`^\s*(?:export\s+)?(?:default\s+)?(?:public|private|protected|internal|static|async|override|virtual|final|abstract|inline|unsafe|pub(?:\([^)]*\))?|\s)*` +
  String.raw`(?:function\*?\s+\w+|fn\s+\w+|func\s+(?:\([^)]*\)\s*)?\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>` +
  String.raw`|[\w<>\[\],.?*&:\s]+\s+\w+\s*\([^;{}]*\)\s*(?:const\s*)?(?:->\s*[^{]+|:\s*[^{=]+|throws\s+[\w., ]+)?` +
  String.raw`|\w+\s*\([^;{}]*\)\s*(?::\s*[^{=]+)?)\s*\{\s*$`);
const indentOf = (l) => l.length - l.trimStart().length;
const hasAny = (q, t) => { for (const w of t) if (q.has(w)) return true; return false; };
const countCh = (s, ch) => s.split(ch).length - 1;

/** Code as an outline: signatures, classes, imports and docstring first lines; bodies kept only where they match the query. */
export function codeOutline(code, query = "", keepMatching = true) {
  const q = keepMatching ? new Set(terms(query)) : new Set();
  const lines = code.split("\n");
  const out = [];
  const py = lines.filter((l) => PY_DEF.test(l)).length >= lines.filter((l) => BRACE_DEF.test(l)).length;
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (py && PY_DEF.test(line)) {
      const ind = line.match(PY_DEF)[1].length;
      let j = i;
      while (j < lines.length && !lines[j].trimEnd().endsWith(":")) j++;
      out.push(...lines.slice(i, j + 1));
      let k = j + 1;
      const body = [];
      while (k < lines.length && (!lines[k].trim() || indentOf(lines[k]) > ind)) body.push(lines[k++]);
      if (line.trimStart().startsWith("class")) { i = j + 1; continue; }
      if (q.size && hasAny(q, terms(body.join("\n")))) out.push(...body);
      else {
        const first = body.find((b) => b.trim()) || "";
        const pad = " ".repeat(ind + 4);
        if (/^\s*(?:[rubf]*"""|[rubf]*''')/.test(first)) {
          const doc = first.trim().replace(/^["'rubf]+|["'rubf]+$/g, "");
          out.push(doc ? `${pad}"""${doc.split(". ")[0].slice(0, 100)}"""` : pad + "...");
        }
        out.push(pad + "...");
      }
      i = k;
      continue;
    }
    if (!py && BRACE_DEF.test(line)) {
      let depth = countCh(line, "{") - countCh(line, "}");
      let k = i + 1;
      const body = [];
      while (k < lines.length && depth > 0) { depth += countCh(lines[k], "{") - countCh(lines[k], "}"); body.push(lines[k++]); }
      if (q.size && hasAny(q, terms(body.join("\n")))) out.push(line, ...body);
      else out.push(line.trimEnd() + " ... }");
      i = k;
      continue;
    }
    out.push(line);
    i++;
  }
  return out.join("\n").replace(/\n{3,}/g, "\n\n");
}

const CONTEXT_TAGS = "documents?|context|data|sources?|search_results?|passages?|articles?|transcript|knowledge|reference|retrieved|notes?|kb";
const HISTORY_TAGS = "history|conversation|chat_history|chat|messages|dialogue";
const TOOL_TAGS = "tool_output|tool_result|tool_results|function_result|logs?|output|api_response|observation";
const CODE_TAGS = "code|file|files|source_code|codebase|repo|repository";
const SEGMENT = new RegExp(`<(?<tag>(?:${CONTEXT_TAGS}|${HISTORY_TAGS}|${TOOL_TAGS}|${CODE_TAGS}))(?<attrs>\\b[^>]*)>(?<body>[\\s\\S]*?)</\\k<tag>\\s*>`, "gi");

function findQuery(text) {
  const ms = [...text.matchAll(/^\s*(?:\w+\s+)?(?:question|query|task|request|ask)\s*:\s*(.+)$/gim)];
  for (const m of ms.reverse()) if (!/^\s*\{\{?\s*\w+\s*\}?\}\s*$/.test(m[1])) return m[1].trim();
  const tail = text.replace(SEGMENT, " ").slice(-600);
  const qs = tail.match(/[^.!?\n]{8,}\?/g);
  return qs ? qs[qs.length - 1].trim() : "";
}

export function pruneExamples(text, keep = 3) {
  const pat = /(^[ \t]*(?:example\s*\d*\s*:\s*\n)?[ \t]*(?:email|input|text|review|ticket|q|question|user)\s*:[^\n]*\n[ \t]*(?:category|label|output|answer|a|sentiment|intent|class)\s*:\s*([^\n]*)\n?)/gim;
  const filled = [...text.matchAll(pat)].filter((b) => b[2].trim() && !/^\s*\{/.test(b[2]));
  if (filled.length <= keep) return [text, 0];
  const chosen = [], labels = new Set();
  for (const b of filled) { const lab = b[2].trim().toLowerCase(); if (!labels.has(lab) && chosen.length < keep) { chosen.push(b); labels.add(lab); } }
  for (const b of filled) { if (chosen.length >= keep) break; if (!chosen.includes(b)) chosen.push(b); }
  const drop = filled.filter((b) => !chosen.includes(b)).sort((a, b) => b.index - a.index);
  for (const b of drop) text = text.slice(0, b.index) + text.slice(b.index + b[0].length);
  return [text.replace(/\n{3,}/g, "\n\n"), drop.length];
}

/** Shrink a whole prompt toward a token budget, part by part. */
export const ANSWER_STYLES = {
  short: "Answer briefly. No preamble; don't restate the question.",
  terse: "Answer tersely: no preamble, no restating, fragments OK. Keep code, numbers, names, citations and warnings exact.",
  keywords: "Answer with the key words or number only, then citations if asked. Keep code and warnings exact.",
};

export function slim(text, { query = "", budget, level = "max", maxExamples = 3, counter = estimateTokens, auto = 0.4, answer = "" } = {}) {
  const before = counter(text);
  query = query || findQuery(text);
  const segs = [...text.matchAll(SEGMENT)];
  let holder = text;
  segs.slice().reverse().forEach((m, i) => {
    const idx = segs.length - 1 - i;
    const bodyStart = m.index + m[0].indexOf(">") + 1;
    const bodyEnd = bodyStart + m.groups.body.length;
    holder = holder.slice(0, bodyStart) + `\x03SEG${idx}\x03` + holder.slice(bodyEnd);
  });
  const strip = (t) => t.replace(/\x03SEG\d+\x03/g, "");
  const isKind = (tags, tag) => new RegExp(`^(?:${tags})$`).test(tag);
  const bodies = segs.map((m) => {
    const tag = m.groups.tag.toLowerCase();
    const kind = isKind(HISTORY_TAGS, tag) ? "history" : isKind(TOOL_TAGS, tag) ? "tool" : isKind(CODE_TAGS, tag) ? "code" : "context";
    return [kind, tag, m.groups.body];
  });
  let instr = holder, removed = 0;
  if (maxExamples != null && level === "max") [instr, removed] = pruneExamples(instr, maxExamples);
  // The question stays word for word (CAVEWOMAN, EMNLP 2026).
  const qText = query && query.length >= 8 && instr.includes(query) ? query : "";
  if (qText) instr = instr.split(qText).join("\x03QRY\x03");
  const stripMarks = (t) => strip(t.split("\x03QRY\x03").join(qText));
  const originalInstr = stripMarks(instr);
  const order = ["safe", "aggressive", "max"];
  const ladder = order.filter((lv) => order.indexOf(lv) <= order.indexOf(level)).reverse();
  let levelUsed = "none", instrOut = instr, chk = null;
  for (const lv of ladder) {
    const cand = optimize(instr, { level: lv, counter }).optimized;
    const c = checkPreservation(originalInstr, stripMarks(cand));
    if (c.passed) { levelUsed = lv; instrOut = cand; chk = c; break; }
  }
  instrOut = instrOut.split("\x03QRY\x03").join(qText);
  const parts = [{ part: "instructions", before: counter(strip(holder)), after: counter(strip(instrOut)), examples_removed: removed, level: levelUsed }];
  const segBefore = bodies.map(([, , b]) => counter(b));
  const fixed = counter(strip(instrOut));
  const room = budget == null ? null : Math.max(budget - fixed, Math.floor(budget / 2));
  const totalSeg = segBefore.reduce((a, b) => a + b, 0) || 1;
  const newBodies = bodies.map(([kind, tag, body], i) => {
    const nb = segBefore[i];
    const share = room == null ? null : Math.max(1, Math.floor(room * nb / totalSeg));
    let out;
    if (kind === "tool") {
      out = slimToolOutput(body);
      if (share != null && counter(out) > share) out = compressContext(out, { query, budget: share, counter }).compressed;
    } else if (kind === "code") out = share == null || counter(body) <= share ? body : codeOutline(body, query);
    else if (kind === "history") out = compressHistory(body, { query, budget: share ?? Math.floor(nb / 2), counter });
    else out = compressContext(body, { query, budget: share ?? undefined, ratio: share ? undefined : 0.35, counter, auto }).compressed;
    parts.push({ part: `<${tag}> (${kind})`, before: nb, after: counter(out) });
    return (body.startsWith("\n") ? "\n" : "") + out.trim() + (body.endsWith("\n") ? "\n" : "");
  });
  let prompt = instrOut.replace(/\x03SEG(\d+)\x03/g, (_, i) => newBodies[Number(i)]);
  if (answer) {
    if (!ANSWER_STYLES[answer]) throw new Error("answer must be short, terse or keywords");
    prompt = prompt.trimEnd() + "\n" + ANSWER_STYLES[answer] + "\n";
    parts.push({ part: `answer style (${answer})`, before: 0, after: counter(ANSWER_STYLES[answer]) });
  }
  const after = counter(prompt);
  return { prompt, tokens_before: before, tokens_after: after, saved_pct: before ? Math.round(1000 * (before - after) / before) / 10 : 0,
    query, parts, check: checkPreservation(originalInstr, strip(instrOut)) };
}
