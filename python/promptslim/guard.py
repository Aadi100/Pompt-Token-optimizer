"""LLM rewrite and the A/B quality guard.

The guard answers one question: on these test inputs, does the optimized
prompt do the job at least as well as the original? It runs both prompts on
every case, scores outputs with deterministic checks, and asks a judge model
to compare the two answers in both orders (to cancel position bias). A
rewrite is accepted only if checks don't regress and the judge win rate stays
within the tolerance. "No quality loss" is therefore a measured claim about
your cases, never a guarantee.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from .core import check_preservation, estimate_tokens, optimize
from .providers import Provider, ProviderError, get_provider

REWRITE_SYSTEM = """You compress prompts for large language models. Rewrite the prompt so it uses as few tokens as possible while making the model behave exactly the same.

Keep, exactly: every instruction, constraint, condition and exception; every fact, name and number; every placeholder like {var} or {{var}}; tags like <doc>; code and JSON; quoted strings; the required output format; examples (shorten their wording only if their format and labels stay identical).
Remove: politeness, preambles, sign-offs, repeated or restated rules, hedges, filler words, explanations the model doesn't need, decorative formatting.
Prefer short imperative sentences and compact lists. Merge instructions that say the same thing. Keep the prompt's language and its order of sections unless moving changing content (dates, user data, placeholders) to the end is clearly safe.
Never add new instructions, never answer the prompt, never drop a "not"/"never"/"only".

Return only the rewritten prompt inside <optimized_prompt></optimized_prompt>."""

JUDGE_SYSTEM = """You are a strict evaluator. Two responses (A and B) were produced for the same task. Decide which better follows the task instructions: correctness, completeness, required format, constraints and tone. Do not prefer the longer answer unless the instructions call for more detail. If they are equally good, say tie.

Reply with JSON only: {"winner": "A" | "B" | "tie", "reason": "<one sentence>"}"""


def llm_rewrite(prompt: str, provider: Provider, target: Optional[str] = None) -> str:
    """Ask a model to compress the prompt; returns the rewritten text."""
    hint = f"\nAim for about {target} of the original length if that is possible without losing anything." if target else ""
    out = provider.complete(REWRITE_SYSTEM + hint, f"<prompt>\n{prompt}\n</prompt>", max_tokens=max(1024, estimate_tokens(prompt) * 2))
    m = re.search(r"<optimized_prompt>\s*([\s\S]*?)\s*</optimized_prompt>", out.text)
    if not m:
        raise ProviderError("rewrite model did not return <optimized_prompt> tags")
    return m.group(1).strip() + ("\n" if prompt.endswith("\n") else "")


# ---------------------------------------------------------------------------
# Test cases and checks
# ---------------------------------------------------------------------------


@dataclass
class Case:
    input: str = ""
    vars: Dict[str, str] = field(default_factory=dict)
    checks: Dict = field(default_factory=dict)
    id: str = ""


def load_cases(path: str) -> List[Case]:
    """JSONL (one case per line) or a JSON list. Fields: input, vars, checks, id."""
    with open(path, encoding="utf-8") as fh:
        raw = fh.read().strip()
    items = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
    cases = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            it = {"input": it}
        cases.append(Case(it.get("input", ""), it.get("vars", {}), it.get("checks", {}), str(it.get("id", i + 1))))
    return cases


def render(prompt: str, case: Case, input_var: str = "input"):
    """Return (system, user). If the prompt has {placeholders}, fill them from
    case.vars (and {input}); the filled prompt becomes the user message.
    Otherwise the prompt is the system prompt and case.input the user message."""
    names = set(re.findall(r"\{\{?\s*([A-Za-z_][\w.\-]*)\s*\}?\}", prompt))
    if names:
        vals = dict(case.vars)
        vals.setdefault(input_var, case.input)

        def fill(m):
            k = m.group(1) or m.group(2)
            return str(vals[k]) if k in vals else m.group(0)

        filled = re.sub(r"\{\{\s*([A-Za-z_][\w.\-]*)\s*\}\}|\{([A-Za-z_][\w.\-]*)\}", fill, prompt)
        extra = case.input if case.input and input_var not in names else ""
        return "", filled + ("\n\n" + extra if extra else "")
    return prompt, case.input or "(no input)"


def run_checks(text: str, checks: Dict) -> Dict[str, bool]:
    """Deterministic checks. Supported keys:
    contains, not_contains, regex, not_regex (lists), equals, one_of (list),
    json (true), json_keys (list), max_words, min_words, max_chars."""
    r: Dict[str, bool] = {}
    t = text.strip()
    low = t.lower()
    for s in checks.get("contains", []):
        r[f"contains:{s}"] = s.lower() in low
    for s in checks.get("not_contains", []):
        r[f"not_contains:{s}"] = s.lower() not in low
    for p in checks.get("regex", []):
        r[f"regex:{p}"] = re.search(p, t, re.S) is not None
    for p in checks.get("not_regex", []):
        r[f"not_regex:{p}"] = re.search(p, t, re.S) is None
    if "equals" in checks:
        r["equals"] = t.lower() == str(checks["equals"]).strip().lower()
    if "one_of" in checks:
        r["one_of"] = t.lower() in [str(x).lower() for x in checks["one_of"]]
    if checks.get("json") or checks.get("json_keys"):
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
        try:
            obj = json.loads(body)
            r["json"] = True
            for k in checks.get("json_keys", []):
                r[f"json_key:{k}"] = isinstance(obj, dict) and k in obj
        except Exception:
            r["json"] = False
            for k in checks.get("json_keys", []):
                r[f"json_key:{k}"] = False
    words = len(t.split())
    if "max_words" in checks:
        r["max_words"] = words <= int(checks["max_words"])
    if "min_words" in checks:
        r["min_words"] = words >= int(checks["min_words"])
    if "max_chars" in checks:
        r["max_chars"] = len(t) <= int(checks["max_chars"])
    return r


def _judge(judge: Provider, task: str, case_input: str, a: str, b: str) -> str:
    user = (
        f"<task_instructions>\n{task}\n</task_instructions>\n<task_input>\n{case_input}\n</task_input>\n"
        f"<response_A>\n{a}\n</response_A>\n<response_B>\n{b}\n</response_B>"
    )
    out = judge.complete(JUDGE_SYSTEM, user, max_tokens=300).text
    m = re.search(r"\{[\s\S]*\}", out)
    try:
        w = json.loads(m.group(0))["winner"] if m else "tie"
    except Exception:
        w = "tie"
    w = str(w).strip().upper()
    return w if w in ("A", "B") else "tie"


@dataclass
class CaseResult:
    id: str
    original_output: str
    optimized_output: str
    original_checks: Dict[str, bool]
    optimized_checks: Dict[str, bool]
    judge: str  # "optimized", "original", "tie"
    tokens: Dict[str, int]


@dataclass
class GuardReport:
    accepted: bool
    reason: str
    cases: int
    win_rate: float  # optimized wins + half ties, 0..1
    wins: int
    ties: int
    losses: int
    check_pass_original: float
    check_pass_optimized: float
    prompt_tokens_original: int
    prompt_tokens_optimized: int
    avg_input_tokens: Dict[str, float]
    avg_output_tokens: Dict[str, float]
    tokens_exact: bool
    preservation: Dict
    details: List[CaseResult] = field(default_factory=list)

    def to_dict(self, details: bool = True) -> dict:
        d = asdict(self)
        if not details:
            d.pop("details")
        return d


def ab_test(
    original: str,
    optimized: str,
    cases: List[Case],
    model: Optional[str] = None,
    judge_model: Optional[str] = None,
    tolerance: float = 0.05,
    samples: int = 1,
    max_tokens: int = 1024,
    provider: Optional[Provider] = None,
    judge: Optional[Provider] = None,
    seed: int = 0,
) -> GuardReport:
    """Run both prompts on every case and decide whether to accept the rewrite."""
    if not cases:
        raise ValueError("the A/B guard needs at least one test case")
    prov = provider or get_provider(model)
    jud = judge or (get_provider(judge_model) if judge_model else prov)
    rng = random.Random(seed)
    wins = ties = losses = 0
    pa = pb = 0.0
    ntot = 0
    tok = {"in_a": 0, "in_b": 0, "out_a": 0, "out_b": 0}
    exact = True
    details = []
    for case in cases:
        for _ in range(samples):
            sa, ua = render(original, case)
            sb, ub = render(optimized, case)
            ra = prov.complete(sa, ua, max_tokens)
            rb = prov.complete(sb, ub, max_tokens)
            exact &= ra.exact_usage and rb.exact_usage
            tok["in_a"] += ra.input_tokens
            tok["in_b"] += rb.input_tokens
            tok["out_a"] += ra.output_tokens
            tok["out_b"] += rb.output_tokens
            ca, cb = run_checks(ra.text, case.checks), run_checks(rb.text, case.checks)
            if ca:
                pa += sum(ca.values()) / len(ca)
                pb += sum(cb.values()) / len(cb)
            ntot += 1
            # Judge against the ORIGINAL instructions, in both orders.
            task_orig = render(original, case)
            task_text = task_orig[0] or task_orig[1]
            first_b = rng.random() < 0.5
            v1 = _judge(jud, task_text, case.input, rb.text if first_b else ra.text, ra.text if first_b else rb.text)
            v2 = _judge(jud, task_text, case.input, ra.text if first_b else rb.text, rb.text if first_b else ra.text)
            # map verdicts to "opt"/"orig"
            def who(v, b_is_a):
                if v == "tie":
                    return "tie"
                return "opt" if (v == "A") == b_is_a else "orig"

            w1, w2 = who(v1, first_b), who(v2, not first_b)
            if w1 == w2 and w1 != "tie":
                verdict = "optimized" if w1 == "opt" else "original"
            else:
                verdict = "tie"  # disagreement across orders counts as a tie
            wins += verdict == "optimized"
            losses += verdict == "original"
            ties += verdict == "tie"
            details.append(CaseResult(case.id, ra.text, rb.text, ca, cb, verdict,
                                      {"input_original": ra.input_tokens, "input_optimized": rb.input_tokens,
                                       "output_original": ra.output_tokens, "output_optimized": rb.output_tokens}))
    n = wins + ties + losses
    win_rate = (wins + 0.5 * ties) / n
    has_checks = any(c.checks for c in cases)
    cpa = pa / ntot if has_checks else 1.0
    cpb = pb / ntot if has_checks else 1.0
    pres = check_preservation(original, optimized).to_dict()
    reasons = []
    if cpb + 1e-9 < cpa:
        reasons.append(f"checks regressed ({cpb:.0%} vs {cpa:.0%})")
    if win_rate < 0.5 - tolerance:
        reasons.append(f"judge preferred the original (optimized win rate {win_rate:.0%}, floor {0.5 - tolerance:.0%})")
    if not pres["passed"]:
        reasons.append("preservation check failed: " + ", ".join(pres["missing"]))
    total_a = tok["in_a"] + tok["out_a"]
    total_b = tok["in_b"] + tok["out_b"]
    if total_b > total_a:
        reasons.append(f"optimized prompt used more total tokens ({total_b} vs {total_a}) on these cases")
    accepted = not reasons
    reason = "quality held within tolerance and total tokens went down" if accepted else "; ".join(reasons)
    return GuardReport(
        accepted, reason, n, round(win_rate, 3), wins, ties, losses, round(cpa, 3), round(cpb, 3),
        prov.count_tokens(original)[0], prov.count_tokens(optimized)[0],
        {"original": tok["in_a"] / n, "optimized": tok["in_b"] / n},
        {"original": tok["out_a"] / n, "optimized": tok["out_b"] / n},
        exact, pres, details,
    )


@dataclass
class AutoResult:
    chosen: str
    prompt: str
    candidates: List[Dict]
    report: Optional[Dict]


def auto_optimize(
    prompt: str,
    cases: Optional[List[Case]] = None,
    model: Optional[str] = None,
    judge_model: Optional[str] = None,
    rewrite_model: Optional[str] = None,
    tolerance: float = 0.05,
    use_llm: bool = True,
    provider: Optional[Provider] = None,
) -> AutoResult:
    """Build candidates (LLM rewrite, aggressive rules, safe rules), try them
    from smallest to largest, and return the smallest one that passes. With no
    cases, only the offline preservation check is applied."""
    cands = []
    if use_llm:
        try:
            rw_prov = provider or get_provider(rewrite_model or model)
            llm_text = llm_rewrite(optimize(prompt, "safe").optimized, rw_prov)
            cands.append(("llm", llm_text))
        except Exception as e:  # keep going with rule-based candidates
            cands.append(("llm-error", str(e)))
    cands.append(("aggressive", optimize(prompt, "aggressive").optimized))
    cands.append(("safe", optimize(prompt, "safe").optimized))
    scored = []
    for name, text in cands:
        if name == "llm-error":
            scored.append({"name": name, "error": text})
            continue
        scored.append({"name": name, "text": text, "tokens": estimate_tokens(text),
                       "preservation": check_preservation(prompt, text).to_dict()})
    order = sorted([c for c in scored if "text" in c], key=lambda c: c["tokens"])
    for c in order:
        if not c["preservation"]["passed"]:
            c["result"] = "rejected: preservation check failed"
            continue
        if c["tokens"] >= estimate_tokens(prompt):
            c["result"] = "skipped: no saving"
            continue
        if cases:
            rep = ab_test(prompt, c["text"], cases, model, judge_model, tolerance, provider=provider)
            c["result"] = ("accepted: " if rep.accepted else "rejected: ") + rep.reason
            if rep.accepted:
                return AutoResult(c["name"], c["text"], scored, rep.to_dict(details=False))
        else:
            c["result"] = "accepted on preservation check only (no test cases given)"
            return AutoResult(c["name"], c["text"], scored, None)
    return AutoResult("original", prompt, scored, None)
