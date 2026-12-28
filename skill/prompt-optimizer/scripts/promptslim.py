#!/usr/bin/env python3
"""promptslim core: offline, zero-dependency prompt optimizer.

This one file works on its own (it is also bundled in the Agent Skill as
scripts/promptslim.py). It does four things without any model or network:

  count     estimate tokens (heuristic; use a real tokenizer for exact counts)
  optimize  deterministic rewrites that remove filler and repetition
  check     preservation check: did the rewrite keep placeholders, numbers,
            URLs, quoted strings, code, tags and hard constraints?
  analyze   find token waste and cost levers (caching layout, output
            length, few-shot count, verbose reasoning, routing) as a report

Run:  python3 promptslim.py optimize prompt.txt
      python3 promptslim.py check original.txt optimized.txt
      python3 promptslim.py analyze prompt.txt --report report.md
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

__version__ = "0.8.0"

# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

_TOKEN_PIECE = re.compile(
    r"[A-Za-z]+|\d+|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W\d_]+|[^\s\w]+|_+|\n"
)


def estimate_tokens(text: str) -> int:
    """Heuristic token count calibrated against OpenAI's o200k_base tokenizer.

    On English prose, prompts, Markdown and code it lands within about 5% of
    o200k_base (mean error 3.4% on the calibration set). Other tokenizers
    (Claude, Gemini, Llama) differ, so use a provider tokenizer for exact,
    billing-grade counts. Relative savings between two versions of the same
    prompt are reliable either way.
    """
    if not text:
        return 0
    total = 0.0
    for m in _TOKEN_PIECE.finditer(text):
        p = m.group(0)
        c = p[0]
        if p == "\n":
            total += 0.1
        elif c.isascii() and c.isalpha():
            total += 0.95 + 0.2 * max(0, len(p) - 6)
        elif c.isdigit() and c.isascii():
            total += math.ceil(len(p) / 3)
        elif "\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af":
            total += 1
        elif c.isalpha():  # other scripts: roughly 2.5 characters per token
            total += max(1, len(p) / 2.5)
        else:  # punctuation runs merge: "```", "**", "->", "),"
            total += 1 + 0.1 * (len(p) - 1)
    return int(math.floor(total + 0.5))  # half-up, same as JS Math.round


# ---------------------------------------------------------------------------
# Protection of spans that must never be rewritten
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
# Content inside these tags is data or examples: never rewrite it.
_DATA_TAGS = re.compile(
    r"<(doc|document|documents|data|context|example|examples|input|output|quote|text|transcript|email|"
    r"article|code|sample|samples|reference|source|invoice|record|passage|query|question)\b[^>]*>[\s\S]*?</\1\s*>",
    re.I,
)
_PROTECT = re.compile(
    "|".join(
        [
            r"`[^`\n]+`",  # inline code
            r"\{\{[^{}\n]+\}\}",  # {{var}}
            r"\$\{[^}\n]+\}",  # ${var}
            r"\{[A-Za-z_][\w.\-]*\}",  # {var}
            r"<<[^<>\n]+>>",  # <<var>>
            r"\[\[[^\[\]\n]+\]\]",  # [[var]]
            r"https?://[^\s)\]>\"']+",  # URLs
            r"[\w.+-]+@[\w-]+\.[\w.-]+",  # emails
            r"</?[A-Za-z][\w\-]*(?:\s[^<>\n]*)?/?>",  # XML/HTML tags
            r"\"[^\"\n]{1,200}\"",  # "quoted"
            r"\u201c[^\u201d\n]{1,200}\u201d",  # curly quotes
        ]
    )
)


def _protect(text: str) -> Tuple[str, List[str]]:
    saved: List[str] = []

    def keep(m: "re.Match[str]") -> str:
        g = m.group(0)
        saved.append(g)
        # Bare tags get a different marker: text right after a tag starts a sentence.
        sentence_start = g.startswith("---\n") or (g.startswith("<") and g.endswith(">") and not g.startswith("<<"))
        mark = "\x01" if sentence_start else "\x00"
        return f"{mark}{len(saved) - 1}{mark}"

    text = re.sub(r"^---\n[\s\S]*?\n---(?:\n|$)", keep, text)  # YAML frontmatter
    text = _FENCE.sub(keep, text)
    text = _DATA_TAGS.sub(keep, text)
    text = _PROTECT.sub(keep, text)
    return text, saved


def _restore(text: str, saved: List[str]) -> str:
    # Fenced blocks may themselves contain sentinels only if nested; restore
    # repeatedly until stable.
    for _ in range(3):
        new = re.sub(r"[\x00\x01](\d+)[\x00\x01]", lambda m: saved[int(m.group(1))], text)
        if new == text:
            break
        text = new
    return text


# ---------------------------------------------------------------------------
# Rewrite rules
# ---------------------------------------------------------------------------

@dataclass
class Rule:
    id: str
    level: str  # "safe" or "aggressive"
    description: str
    fn: Callable[[str], Tuple[str, int]]


def _sub(pattern: str, repl, text: str, flags: int = 0) -> Tuple[str, int]:
    return re.subn(pattern, repl, text, flags=flags)


def _cap_after(text: str) -> str:
    """Capitalize a word only where a removal (marked \x02) left it starting a
    sentence, then drop the markers. Identifiers (snake_case, digits) are left alone."""
    text = re.sub(
        r"(^|[.!?][ \t]+|[.!?:][ \t]*\n[ \t]*|\n[ \t]*\n[ \t]*|\x01|\n[ \t]*(?:[-*]|\d+[.)])[ \t]+)\x02[\x02 \t]*([a-z])(?=[a-z']*(?:[\s,.;:!?)]|$))",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
    )
    return text.replace("\x02", "")


def rule_whitespace(text: str) -> Tuple[str, int]:
    n = 0
    text, k = _sub(r"[ \t]+\n", "\n", text)
    n += k
    text, k = _sub(r"\n{3,}", "\n\n", text)
    n += k
    text, k = _sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", text)
    n += k
    text, k = _sub(r"(?<=\w) +([,.;:!?])(?=\s|$)", r"\1", text)
    n += k
    return text.strip() + ("\n" if text.endswith("\n") else ""), n


_FILLER_SENTENCES = [
    r"thank(?:s| you)(?: (?:so|very) much)?(?: in advance)?(?: for (?:your|the) (?:help|assistance|time))?[.!]*",
    r"i (?:really )?appreciate (?:your|the) (?:help|assistance|time)[.!]*",
    r"i hope (?:this|that) (?:makes sense|is clear|helps)[.!]*",
    r"let me know if you (?:have any questions|need (?:anything|more)[^.!\n]*)[.!]*",
    r"good luck[.!]*",
]

_FILLER_PREFIXES = [
    r"(?:as an ai(?: language model)?|as a large language model),\s*",
    r"it is (?:very |really )?important to (?:note|remember|keep in mind) that\s+",
    r"it should be noted that\s+",
    r"it is (?:very |really |extremely )?(?:important|essential|crucial|critical|vital) (?:that you|for you to|to)\s+",
    r"please note that\s+",
    r"i would (?:like|love) (?:for )?you to\s+",
    r"i want you to\s+",
    r"i need you to\s+",
    r"your (?:task|job|goal|role|mission) is to\s+",
    r"you (?:should|need to|will need to)\s+(?!not\b|never\b|have\b|n't\b)",
    r"(?:be sure|make sure|remember|don't forget|do not forget) to\s+",
    r"(?:keep|bear) in mind that\s+",
    r"(?:please\s+)?kindly\s+",
    r"please\s+(?=[a-z])",
]


def rule_filler(text: str) -> Tuple[str, int]:
    n = 0
    def drop(m: "re.Match[str]") -> str:
        nonlocal n
        # Text right after a colon is content to reproduce ("Sign off with:\nThank you!").
        if m.string[: m.start()].rstrip(" \t\n").endswith(":"):
            return m.group(0)
        n += 1
        return " "

    for pat in _FILLER_SENTENCES:
        text = re.sub(r"(?:(?<=^)|(?<=[.!?\n\x01]))[ \t]*" + pat + r"[ \t]*", drop, text, flags=re.I)
    # "Can you (please) summarize X?" -> "Summarize X."
    text, k = _sub(
        r"(?:(?<=^)|(?<=[.!?\n]\s)|(?<=\n)|(?<=\x01))(?:could|can|would|will) you(?: please)?\s+([a-z][^?\n\x00]*)\?",
        lambda m: "\x02" + m.group(1) + ".",
        text,
        re.I,
    )
    n += k
    for pat in _FILLER_PREFIXES:
        text, k = _sub(r"(?:(?<=^)|(?<=[.!?]\s)|(?<=\n)|(?<=\x01)|(?<=\x02)|(?<=\n[-*] )|(?<=\n\d\. ))" + pat, "\x02", text, re.I)
        n += k
    text = _cap_after(text)
    if n:
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"^\s+(?=\S)", "", text)
    return text, n


_PHRASES: List[Tuple[str, str]] = [
    (r"in order to", "to"),
    (r"so as to", "to"),
    (r"due to the fact that", "because"),
    (r"owing to the fact that", "because"),
    (r"in spite of the fact that", "although"),
    (r"despite the fact that", "although"),
    (r"in the event that", "if"),
    (r"in the case that", "if"),
    (r"at this point in time", "now"),
    (r"at the present time", "now"),
    (r"for the purpose of", "for"),
    (r"with regard to", "about"),
    (r"in regard to", "about"),
    (r"prior to", "before"),
    (r"subsequent to", "after"),
    (r"a large number of", "many"),
    (r"a great deal of", "much"),
    (r"the majority of", "most"),
    (r"a small number of", "a few"),
    (r"each and every", "every"),
    (r"first and foremost", "first"),
    (r"is able to", "can"),
    (r"are able to", "can"),
    (r"has the ability to", "can"),
    (r"have the ability to", "can"),
    (r"make sure that", "ensure"),
    (r"take into account", "consider"),
    (r"take into consideration", "consider"),
    (r"in a timely manner", "promptly"),
    (r"on a daily basis", "daily"),
    (r"on a regular basis", "regularly"),
    (r"until such time as", "until"),
    (r"in the near future", "soon"),
    (r"it is possible that", "possibly"),
    (r"the reason why is that", "because"),
    (r"provide a summary of", "summarize"),
    (r"give a summary of", "summarize"),
    (r"provide an explanation of", "explain"),
    (r"provide a description of", "describe"),
    (r"come to a conclusion", "conclude"),
    (r"in addition to that", "also"),
    (r"in addition,", "also,"),
    (r"as well as", "and"),
    (r"ensure that", "ensure"),
    (r"a variety of", "various"),
    (r"in the form of", "as"),
    (r"on the basis of", "based on"),
    (r"in the absence of", "without"),
    (r"with the exception of", "except"),
    (r"each one of", "each of"),
    (r"any and all", "all"),
    (r"in excess of", "more than"),
]


def rule_phrases(text: str) -> Tuple[str, int]:
    n = 0
    for pat, repl in _PHRASES:

        def keep_case(m: "re.Match[str]", repl: str = repl) -> str:
            s = m.group(0)
            return repl[0].upper() + repl[1:] if s[0].isupper() else repl

        text, k = _sub(r"\b" + pat + r"\b", keep_case, text, re.I)
        n += k
    return text, n


def rule_emphasis(text: str) -> Tuple[str, int]:
    n = 0
    text, k = _sub(r"(?<=[A-Za-z)])!{2,}(?=\s|$)", "!", text)
    n += k
    text, k = _sub(r"(?<=[A-Za-z)])\?{2,}(?=\s|$)", "?", text)
    n += k
    text, k = _sub(r"\b(very|really|extremely|super)( \1\b)+", r"\1", text, re.I)
    n += k
    text, k = _sub(r"\b(IMPORTANT|NOTE|CRITICAL|WARNING):\s*\1:", r"\1:", text)
    n += k
    return text, n


def _norm_sentence(s: str) -> str:
    key = re.sub(r"[^a-z0-9\x00]+", " ", s.lower()).strip()
    return re.sub(r"^(?:(?:important|note|critical|warning|reminder|remember) )+", "", key)


_SENT_SPLIT = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z\x00\x01\"'(])")


_CODE_LINE = re.compile(
    r"[;{}]\s*$|^\s{4,}\S|\b(?:def|const|let|var|import|return|function|class|if|elif|for|while)\b.*[:({=]|\w\(.*\)\s*$|^\s*[a-z_][\w-]*:\s"
)


def rule_dedupe(text: str) -> Tuple[str, int]:
    """Drop repeated sentences (6+ words) and repeated lines, keeping the first.
    Lines that look like code or key: value data are never touched."""
    seen = set()
    removed = 0
    out_lines = []
    for line in text.split("\n"):
        if _CODE_LINE.search(line):
            out_lines.append(line)
            continue
        parts = _SENT_SPLIT.split(line)
        kept = []
        for p in parts:
            key = _norm_sentence(p)
            if len(key.split()) >= 6:
                if key in seen:
                    removed += 1
                    continue
                seen.add(key)
            kept.append(p)
        new_line = " ".join(kept).rstrip()
        if line.strip() and not new_line.strip():
            continue  # whole line was a duplicate
        out_lines.append(new_line if kept else line)
    return "\n".join(out_lines), removed


_INTENSIFIERS = r"\b(?:really|basically|actually|literally|totally|definitely|certainly|essentially|of course),?\s+"


def rule_intensifiers(text: str) -> Tuple[str, int]:
    text, n = _sub(_INTENSIFIERS, "\x02", text, re.I)
    return _cap_after(text), n


def rule_markdown(text: str) -> Tuple[str, int]:
    n = 0
    text, k = _sub(r"\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*", r"\1", text)
    n += k
    text, k = _sub(r"(?m)^[ \t]*(?:-{3,}|\*{3,}|_{3,}|={3,})[ \t]*\n", "", text)
    n += k
    return text, n


def _json_compact(body: str) -> str:
    """Remove whitespace outside strings; keeps numbers and key order as written."""
    out, in_str, esc = [], False, False
    for ch in body:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif ch not in " \t\r\n":
            out.append(ch)
    return "".join(out)


def rule_json_minify(text: str) -> Tuple[str, int]:
    """Minify JSON inside ```json fences (aggressive: changes example layout)."""
    n = 0

    def mini(m: "re.Match[str]") -> str:
        nonlocal n
        body = m.group(2)
        try:
            json.loads(body)
        except Exception:
            return m.group(0)
        small = _json_compact(body)
        if len(small) < len(body.strip()):
            n += 1
            return f"{m.group(1)}{small}\n```"
        return m.group(0)

    text = re.sub(r"(```json[ \t]*\n)([\s\S]*?)\n?```", mini, text)
    return text, n


def rule_generic_role(text: str) -> Tuple[str, int]:
    """Drop role lines that carry no information ('You are an AI assistant.')."""
    text, n = _sub(
        r"(?im)(?:^|(?<=[.!?]\s))you are (?:a |an )?(?:helpful |friendly |smart |useful )*(?:ai |artificial intelligence )?(?:assistant|chatbot|language model)\.[ \t]*",
        "",
        text,
    )
    return text, n


_KEEP_BEFORE = r"(?!\s+(?:short|brief|concise|long|careful|carefully|strict|strictly|few|little|small|large|clear|clearly|important|precise|precisely)\b)"
_TERSE_SUBS: List[Tuple[str, str]] = [
    # modal openers -> plain imperative (meaning kept: imperative is already an instruction)
    (r"(?:(?<=^)|(?<=[.!?]\s)|(?<=\n)|(?<=\n[-*] )|(?<=\n\d\. )|(?<=\x01))you (?:must|have to|are required to) (?:always )?not\s+", "Don't "),
    (r"(?:(?<=^)|(?<=[.!?]\s)|(?<=\n)|(?<=\n[-*] )|(?<=\n\d\. )|(?<=\x01))you (?:are not allowed to|may not|must never|should never|will never)\s+", "Never "),
    (r"(?:(?<=^)|(?<=[.!?]\s)|(?<=\n)|(?<=\n[-*] )|(?<=\n\d\. )|(?<=\x01))you (?:must|have to|are required to|are expected to|will|can|may)\s+(?!not\b|never\b|be able\b|have\b)", "\x02"),
    # wordy connectors
    (r"\bhere (?:are|is) (?:some|a few|the|an?) (examples?)\b:?", r"\1:"),
    (r"\bthe following\s+", ""),
    (r"\b(?:which|that) (?:is|are) (provided|given|shown|listed|included) (below|above)\b", r"\2"),
    (r",? (?:which|that) (?:is|are) (provided|given|shown|listed) (?:below|above)", ""),
    (r"\bat the end of (?:your|the) (?:response|answer|reply)\b", "at the end"),
    (r"\b(?:in|within) (?:your|the) (?:response|answer|reply)\b", ""),
    (r"\bfor example,?\s", "e.g. "),
    (r"\bthat is,\s", "i.e. "),
    (r"\bis able to\b", "can"),
    (r"\bas well\b", "too"),
    (r"\b(?:extremely|incredibly|truly|really)" + _KEEP_BEFORE + r"\s+", ""),
]


def rule_terse(text: str) -> Tuple[str, int]:
    """Telegraphic instructions (max level): imperative instead of 'you must', fewer
    connectors, no empty adverbs. Negations and conditions are never removed."""
    n = 0
    for pat, repl in _TERSE_SUBS:
        text, k = _sub(pat, repl, text, re.I)
        n += k
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"(?<=\w) +([,.;:])", r"\1", text)
    return _cap_after(text), n


def rule_articles(text: str) -> Tuple[str, int]:
    """Drop 'a', 'an', 'the' (max level). Models read article-less instructions the
    same way; quoted text, code, tags and data are protected before this runs."""
    pat = r"(?<![\w'*_\"\u201c-])(?:the|an|a)(?=[ \t]+[A-Za-z(\x00\x01])(?!\s+(?:few|little|lot|bit|number|couple|while|total|majority|minimum|maximum|max|min)\b)\s+"

    def drop(m: "re.Match[str]") -> str:
        before = m.string[max(0, m.start() - 2): m.start()]
        # keep sentence-initial capitalised "A"/"The" only when it starts a list label like "A)" -- never the case here
        return "\x02" if (m.group(0)[0].isupper() and (not before or before[-1] in "\n.!?:\x01" or before.endswith(". "))) else ""

    text, n = re.subn(pat, drop, text, flags=re.I)
    return _cap_after(text), n


RULES: List[Rule] = [
    Rule("filler", "safe", "Remove politeness, preambles and sign-offs", rule_filler),
    Rule("phrases", "safe", "Replace wordy phrases with short ones", rule_phrases),
    Rule("emphasis", "safe", "Collapse repeated punctuation and doubled words", rule_emphasis),
    Rule("dedupe", "safe", "Remove repeated sentences and lines", rule_dedupe),
    Rule("generic-role", "aggressive", "Drop information-free role lines", rule_generic_role),
    Rule("intensifiers", "aggressive", "Drop empty intensifiers (really, basically...)", rule_intensifiers),
    Rule("markdown", "aggressive", "Drop bold markers and horizontal rules", rule_markdown),
    Rule("terse", "max", "Telegraphic instructions: imperative verbs, fewer connectors", rule_terse),
    Rule("articles", "max", "Drop a/an/the", rule_articles),
    Rule("whitespace", "safe", "Normalize spaces and blank lines", rule_whitespace),
]

LEVELS = {"safe": {"safe"}, "aggressive": {"safe", "aggressive"}, "max": {"safe", "aggressive", "max"}}


@dataclass
class OptimizeResult:
    original: str
    optimized: str
    level: str
    tokens_before: int
    tokens_after: int
    applied: Dict[str, int] = field(default_factory=dict)
    check: Optional[dict] = None

    @property
    def saved(self) -> int:
        return self.tokens_before - self.tokens_after

    @property
    def saved_pct(self) -> float:
        return 100.0 * self.saved / self.tokens_before if self.tokens_before else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["saved"] = self.saved
        d["saved_pct"] = round(self.saved_pct, 1)
        return d


def optimize(
    text: str,
    level: str = "safe",
    counter: Callable[[str], int] = estimate_tokens,
    skip: Optional[List[str]] = None,
) -> OptimizeResult:
    """Apply deterministic rules. `level` is "safe", "aggressive" or "max" (telegraphic)."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}")
    allowed = LEVELS[level]
    skip = set(skip or [])
    work = text.replace("\r\n", "\n")
    applied: Dict[str, int] = {}
    if level in ("aggressive", "max") and "json" not in skip:
        work, k = rule_json_minify(work)
        if k:
            applied["json"] = k
    work, saved = _protect(work)
    for rule in RULES:
        if rule.level not in allowed or rule.id in skip:
            continue
        work, k = rule.fn(work)
        if k:
            applied[rule.id] = applied.get(rule.id, 0) + k
    out = _restore(work, saved)
    res = OptimizeResult(text, out, level, counter(text), counter(out), applied)
    res.check = check_preservation(text, out).to_dict()
    return res


# ---------------------------------------------------------------------------
# Preservation check (offline quality guard)
# ---------------------------------------------------------------------------

_MODAL = re.compile(
    r"\b(?:must|never|always|only|do not|don't|dont|not|no|avoid|unless|except|required?|forbidden|cannot|can't|shall|should)\b",
    re.I,
)
_NEG = re.compile(r"\b(?:never|not|no|don't|dont|avoid|cannot|can't|forbidden|without|except|unless)\b", re.I)
_STOP = set(
    "a an the and or of to in on at for with by from as is are be this that it its your you we our "
    "will shall should must can may please if then than so do does "
    "important note make sure order event very really basically actually above below listed provided following any just simply kindly would like want need should could them they their there which what when where who how into also always only".split()
)


def _extract(pattern: str, text: str, flags: int = 0) -> List[str]:
    return [m.group(0) for m in re.finditer(pattern, text, flags)]


def _stem(w: str) -> str:
    for suf, min_len in (("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if len(w) >= min_len and w.endswith(suf) and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def _content_words(s: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 2}


def _sentences(text: str) -> List[str]:
    out = []
    for line in text.split("\n"):
        out.extend(p.strip() for p in re.split(r"(?<=[.!?;])\s+", line) if p.strip())
    return out


@dataclass
class CheckResult:
    passed: bool
    missing: Dict[str, List[str]]
    warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def check_preservation(original: str, optimized: str) -> CheckResult:
    """Hard check: every placeholder, number, URL, email, quoted string, code
    block and tag in the original must still be in the optimized prompt.
    Soft check: every constraint sentence (must/never/only/...) must still have
    a close match, and a negated rule must stay negated. Hard misses fail;
    soft misses are warnings for a human or an A/B test to settle."""
    missing: Dict[str, List[str]] = {}

    def need(kind: str, items: List[str], hay: str, norm: Callable[[str], str] = lambda s: s) -> None:
        h = norm(hay)
        lost = sorted({i for i in items if norm(i) not in h})
        if lost:
            missing[kind] = lost

    ws = lambda s: re.sub(r"\s+", " ", s).strip()
    fences = _extract(r"```[\s\S]*?```|~~~[\s\S]*?~~~", original)
    fence_bodies = []
    for f in fences:
        body = re.sub(r"^(```|~~~)[^\n]*\n?|(```|~~~)$", "", f)
        fence_bodies.append(body)
    opt_fences = " ".join(_extract(r"```[\s\S]*?```|~~~[\s\S]*?~~~", optimized))
    lost_code = []
    for body in fence_bodies:
        if ws(body) in ws(optimized):
            continue
        try:  # JSON blocks may be minified: compare parsed values
            want = json.loads(body)
            found = False
            for ob in re.findall(r"```json[ \t]*\n([\s\S]*?)\n?```", opt_fences):
                try:
                    if json.loads(ob) == want:
                        found = True
                        break
                except Exception:
                    pass
            if found:
                continue
        except Exception:
            pass
        lost_code.append(body.strip()[:80])
    if lost_code:
        missing["code"] = lost_code

    plain = _FENCE.sub(" ", original)
    need("placeholders", _extract(r"\{\{[^{}\n]+\}\}|\$\{[^}\n]+\}|\{[A-Za-z_][\w.\-]*\}|<<[^<>\n]+>>|\[\[[^\[\]\n]+\]\]|%\(\w+\)s", plain), optimized)
    need("urls", _extract(r"https?://[^\s)\]>\"']+", plain), optimized)
    need("emails", _extract(r"[\w.+-]+@[\w-]+\.[\w.-]+", plain), optimized)
    tags = {re.sub(r"[</>\s].*$", "", t[1:].lstrip("/")) for t in _extract(r"</?[A-Za-z][\w\-]*", plain)}
    need("tags", sorted(tags), optimized, lambda s: s)
    need("quoted", _extract(r"\"[^\"\n]{1,200}\"|\u201c[^\u201d\n]{1,200}\u201d|`[^`\n]+`", plain), optimized, ws)
    # Ordinals that only label examples or list items ("Example 3:", "2.") are not content.
    no_ordinals = re.sub(r"(?im)\b(?:example|step|case|sample|rule|item|part|question)\s+\d+\b|^\s*\d+[.)]\s", " ", plain)
    nums = [n for n in _extract(r"(?<![\w.])\d+(?:[.,:]\d+)*%?", no_ordinals)]
    need("numbers", nums, re.sub(r"```json[\s\S]*?```", " ", optimized) + " " + optimized)

    warnings: List[str] = []
    opt_sents = _sentences(_FENCE.sub(" ", optimized))
    opt_words = [(_content_words(s), bool(_NEG.search(s)), s) for s in opt_sents]
    opt_all = _content_words(_FENCE.sub(" ", optimized))
    seen = set()
    for s in _sentences(plain):
        if not _MODAL.search(s):
            continue
        cw = _content_words(s)
        if len(cw) < 2:
            continue
        key = frozenset(cw)
        if key in seen:
            continue
        seen.add(key)
        best, best_neg, best_ow = 0.0, False, set()
        for ow, oneg, _ in opt_words:
            if not ow:
                continue
            recall = len(cw & ow) / len(cw)
            if recall > best:
                best, best_neg, best_ow = recall, oneg, ow
        if best < 0.6:
            gone = sorted(w for w in cw if w not in opt_all)
            hint = f" (words not found anywhere: {', '.join(gone[:6])})" if gone else " (reworded; words still present)"
            warnings.append(f"Constraint may be lost or reworded: {s[:120]!r}{hint}")
        elif _NEG.search(s) and not best_neg:
            warnings.append(f"Negation may be lost: {s[:120]!r}")
    return CheckResult(passed=not missing, missing=missing, warnings=warnings)


# ---------------------------------------------------------------------------
# Analyzer (advanced mode)
# ---------------------------------------------------------------------------

# Prompt-caching facts per provider (from provider docs; check for updates).
CACHE_MIN_TOKENS = {"anthropic": 512, "openai": 1024, "gemini": 1024, "other": 1024}

CACHE_FACTS = {
    "anthropic": "explicit or automatic cache_control; reads 0.1x input (0.05x on Opus 5.5 / Sonnet 5.5), writes 1.25x (5 min) or 2x (1 h); min prefix 512 tokens on current models; order tools -> system -> messages",
    "openai": "automatic on supported models; min prefix 1,024 tokens; cached input up to 90-95% cheaper; static content first",
    "gemini": "implicit caching on 2.5+ models: 75% discount; min 1,024 (Flash) / 2,048 (Pro) tokens; explicit caching also available",
    "other": "most providers cache only an exact shared prefix: put stable text first, changing text last",
}

_DYNAMIC = [
    (r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?", "ISO date/time"),
    (r"\b(?:today is|current date|current time|the date is|now is)\b", "current date wording"),
    (r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.? \d{1,2},? \d{4}\b", "calendar date"),
    (r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "UUID"),
    (r"\b(?:request|session|trace|user)[ _-]?id\s*[:=]\s*\S+", "request/user id"),
    (r"\{\{\s*[A-Za-z_][\w.]*\s*\}\}|\$\{[^}\n]+\}|\{[A-Za-z_][\w.\-]*\}", "template placeholder (changes per request)"),
]


@dataclass
class Finding:
    id: str
    severity: str  # high / medium / low
    title: str
    detail: str
    est_input_saving: int = 0  # tokens per call
    est_output_saving: int = 0  # tokens per call (rough)
    evidence: List[str] = field(default_factory=list)
    source: str = ""


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def analyze(
    text: str,
    counter: Callable[[str], int] = estimate_tokens,
    provider: str = "other",
    expected_output_tokens: Optional[int] = None,
) -> dict:
    """Return findings that cut tokens or cost, ranked by estimated saving."""
    findings: List[Finding] = []
    total = counter(text)
    lower = text.lower()

    safe = optimize(text, "safe", counter)
    aggr = optimize(text, "aggressive", counter)
    if safe.saved > 0:
        findings.append(Finding(
            "rules-safe", "medium" if safe.saved_pct >= 5 else "low",
            f"Filler and repetition: about {safe.saved} tokens ({safe.saved_pct:.0f}%) can go with safe rewrites",
            "Run `optimize --level safe`. Rules applied: " + ", ".join(f"{k} x{v}" for k, v in safe.applied.items()),
            est_input_saving=safe.saved,
        ))
    if aggr.saved > safe.saved:
        findings.append(Finding(
            "rules-aggressive", "low",
            f"Aggressive rewrites save {aggr.saved - safe.saved} more tokens",
            "Drops intensifiers, bold markers, rules and minifies JSON examples. Check examples still steer format; run the A/B guard.",
            est_input_saving=aggr.saved - safe.saved,
        ))

    # Near-duplicate instructions (not caught by exact dedupe)
    sents = [s for s in _sentences(_FENCE.sub(" ", safe.optimized)) if len(_content_words(s)) >= 4]
    near = []
    for i in range(len(sents)):
        a = _content_words(sents[i])
        for j in range(i + 1, len(sents)):
            b = _content_words(sents[j])
            jac = len(a & b) / len(a | b)
            if 0.6 <= jac < 1.0:
                near.append((sents[i], sents[j]))
    if near:
        cost = sum(counter(b) for _, b in near)
        findings.append(Finding(
            "near-duplicates", "medium",
            f"{len(near)} instruction(s) say nearly the same thing twice",
            "Merge each pair into one sentence. Restated rules cost tokens every call and rarely add compliance.",
            est_input_saving=cost,
            evidence=[f"{a[:70]!r} ~ {b[:70]!r}" for a, b in near[:5]],
        ))

    # Dynamic content early in the prompt breaks prefix caching
    dyn = []
    unfenced = _FENCE.sub(lambda m: " " * len(m.group(0)), text)  # examples in code are static
    for pat, label in _DYNAMIC:
        for m in re.finditer(pat, unfenced, re.I):
            frac = m.start() / max(1, len(text))
            if frac < 0.8:
                dyn.append((label, _line_of(text, m.start()), frac))
    min_cache = CACHE_MIN_TOKENS.get(provider, 1024)
    stable_share = min((frac for _, _, frac in dyn), default=1.0)
    if dyn:
        cacheable_after_fix = total >= min_cache
        findings.append(Finding(
            "cache-breaker", "high" if cacheable_after_fix else "medium",
            "Content that changes per request sits early in the prompt",
            "Prompt caches match an exact prefix, so anything that changes (dates, ids, template variables, user data) ends caching at that point. "
            "Move it to the end, after all stable instructions and examples, so the stable part can be billed at the cache rate on repeat calls. "
            + ("" if cacheable_after_fix else f"At ~{total} tokens this prompt is below the ~{min_cache}-token minimum cache size for this provider, so this matters once the prompt grows or shares a prefix with tools/docs. ")
            + "Provider notes: " + CACHE_FACTS.get(provider, CACHE_FACTS["other"]) + ".",
            est_input_saving=int(total * (1 - stable_share) * 0.9) if cacheable_after_fix else 0,
            evidence=[f"line {ln}: {label} at {frac:.0%} of the prompt" for label, ln, frac in dyn[:6]],
            source="Anthropic, OpenAI and Gemini prompt-caching docs",
        ))
    elif total >= min_cache:
        findings.append(Finding(
            "cache-enable", "high",
            f"Prompt is ~{total} tokens and looks stable: make sure prompt caching is on",
            "Provider notes: " + CACHE_FACTS.get(provider, CACHE_FACTS["other"]) + ". On repeat calls the cached part is billed at a small fraction of input price.",
            est_input_saving=int(total * 0.9),
            source="Provider prompt-caching docs",
        ))

    # Output length control
    shape_words = re.search(
        r"\b(?:words?|sentences?|paragraphs?|bullets?|bullet points|lines?|characters|tokens|concise|brief|short|terse|max(?:imum)?|at most|no more than|limit|json|yaml|csv|format|schema|one word|only the|one of|exactly|only (?:output|return|respond|answer|reply|print)|respond with|reply with)\b",
        lower,
    )
    if not shape_words:
        findings.append(Finding(
            "output-shape", "high",
            "No output length or format is specified",
            "Output tokens usually cost 4-5x input tokens. State the exact shape and length (for example: '3 bullets, max 15 words each' or a JSON schema) and show one short example. "
            "Don't rely on max_tokens to shorten answers: it cuts responses off mid-thought.",
            est_output_saving=int((expected_output_tokens or 400) * 0.4),
            source="Provider price lists (e.g. Claude Opus 5.5: $4 in / $20 out per 1M tokens)",
        ))

    # Verbose visible reasoning
    m = re.search(r"step[- ]by[- ]step|explain your reasoning|show your (?:work|reasoning)|chain[- ]of[- ]thought|think out loud|reason through", lower)
    if m:
        findings.append(Finding(
            "verbose-reasoning", "medium",
            "Prompt asks for visible step-by-step reasoning",
            "If the reasoning isn't needed by the reader, use the model's built-in reasoning/effort setting and ask only for the answer, "
            "or ask for terse drafts ('keep each step to 5 words or fewer', Chain of Draft). Measured: Chain of Draft used as little as 7.6% of "
            "chain-of-thought tokens with matching or better accuracy on its benchmarks. Test on your own cases.",
            est_output_saving=int((expected_output_tokens or 600) * 0.5),
            evidence=[f"line {_line_of(text, m.start())}"],
            source="Chain of Draft, arXiv 2502.18600",
        ))

    # Asks for long output
    vm = re.search(r"\b(?:in (?:great |full )?detail|detailed|comprehensive|thorough(?:ly)?|elaborate|as much detail|exhaustive|explain every)\b", lower)
    if vm:
        findings.append(Finding(
            "verbose-output", "medium",
            f"Prompt asks for long output ('{vm.group(0)}')",
            "Detail costs output tokens on every call. Ask for the detail the reader actually uses, with a length (for example 'one line per change, max 15 words').",
            est_output_saving=int((expected_output_tokens or 400) * 0.4),
            evidence=[f"line {_line_of(text, vm.start())}"],
        ))

    # Question placed before the documents it is about
    qm = re.search(r"\{\{?\s*(?:question|query|task|request)\s*\}?\}|^\s*(?:question|query)\s*:", text, re.I | re.M)
    dm = re.search(r"<(?:documents?|context|data|sources?)\b|\{\{?\s*(?:documents?|context|sources?|data|chunks|passages)\s*\}?\}", text, re.I)
    if qm and dm and qm.start() < dm.start():
        findings.append(Finding(
            "question-first", "medium",
            "The question comes before the documents",
            "Put documents first and the question last: models use the start and end of long inputs best, and the documents then form a shared prefix that can cache.",
            evidence=[f"question at line {_line_of(text, qm.start())}, documents at line {_line_of(text, dm.start())}"],
            source="Lost in the Middle, TACL 2024",
        ))

    # Tool list restated in the prompt
    tools = re.findall(r"(?m)^\s*[-*]?\s*`?[a-z_][a-z0-9_]*\([^)\n]*\)`?\s*:", text)
    if len(tools) >= 2:
        block = "\n".join(l for l in text.splitlines() if re.match(r"\s*[-*]?\s*`?[a-z_][a-z0-9_]*\([^)\n]*\)`?\s*:", l))
        findings.append(Finding(
            "tool-recap", "medium",
            f"{len(tools)} tools are described in the prompt text",
            "If these tools are also sent as tool definitions, delete this list: the definitions already reach the model, so the prose is paid for twice. "
            "If they are not, keep each description to what the name doesn't already say.",
            est_input_saving=counter(block),
        ))

    # JSON with reasoning order
    if re.search(r"\bjson\b", lower) and re.search(r"reason|explanation|rationale|justif", lower):
        rpos = min((p.start() for p in re.finditer(r"\"(?:reason\w*|explanation|rationale|thoughts?)\"", text)), default=-1)
        apos = min((p.start() for p in re.finditer(r"\"(?:answer|label|result|output|decision|verdict|score)\"", text)), default=-1)
        if rpos > apos >= 0:
            findings.append(Finding(
                "json-order", "medium",
                "JSON puts the answer before the reasoning",
                "When a model must write the answer field first, it decides before reasoning. Put the reasoning field first, or drop it and use built-in reasoning. "
                "Measured: strict JSON formats lowered reasoning accuracy in 'Let Me Speak Freely' largely for this reason; for pure classification, JSON helped.",
                source="arXiv 2408.02442",
            ))

    # Few-shot count
    ex = len(re.findall(r"<example\b|^\s*(?:example|input)\s*\d*\s*:|^#+\s*example", text, re.I | re.M))
    if ex > 3:
        per = total // max(1, ex) // 2
        findings.append(Finding(
            "few-shot", "medium",
            f"{ex} examples in the prompt",
            "Two or three varied examples usually steer format as well as many. Keep the most different ones and A/B test the cut.",
            est_input_saving=per * (ex - 3),
        ))

    # Long persona / role boilerplate
    pm = re.search(r"you are (?:a|an) [^.\n]{60,}\.", text, re.I)
    if pm:
        findings.append(Finding(
            "persona", "low",
            "Long role description",
            "One short role line ('You are a tax accountant.') steers as well as a paragraph of adjectives. Keep only details that change answers.",
            est_input_saving=max(0, counter(pm.group(0)) - 8),
            evidence=[pm.group(0)[:100]],
        ))

    # Shouting
    caps = re.findall(r"\b(?:MUST|NEVER|ALWAYS|IMPORTANT|CRITICAL|DO NOT)\b", text)
    if len(caps) >= 4:
        findings.append(Finding(
            "shouting", "low",
            f"{len(caps)} all-caps emphasis words",
            "Recent models follow plain instructions closely; heavy emphasis can make them over-apply a rule. Use calm wording and say why a rule matters. Small token saving, mainly a quality fix.",
            est_input_saving=len(caps),
        ))

    # Big inline documents
    for f in _extract(r"```[\s\S]*?```|<(document|context|data)[^>]*>[\s\S]*?</\1>", text):
        n = counter(f)
        if n > 2000:
            findings.append(Finding(
                "big-context", "medium",
                f"A {n}-token block of reference text is sent on every call",
                "If most calls don't need all of it, retrieve only the relevant part (search, a tool, or a smaller summary). If every call needs it, keep it at the top so it caches.",
                est_input_saving=int(n * 0.6),
            ))
            break

    # Instruction placement in long prompts
    if total > 3000:
        tail = lower[int(len(lower) * 0.85):]
        if not re.search(r"\?|\b(?:answer|respond|return|output|task|question|instructions?)\b", tail):
            findings.append(Finding(
                "placement", "low",
                "Long prompt doesn't restate the task near the end",
                "Models use information at the start and end of long inputs best. Put long documents first and the question or task last.",
                source="Lost in the Middle, TACL 2024",
            ))

    # Routing hint
    simple = re.search(r"\b(classify|categorize|label|extract|tag|detect language|translate|format|convert|rewrite|summarize|yes or no)\b", lower)
    hard = re.search(r"\b(prove|plan|debug|refactor|architect|multi-step|agent|tool|research|analy[sz]e deeply|write code|implement)\b", lower)
    if simple and not hard:
        findings.append(Finding(
            "routing", "medium",
            f"Task looks simple ('{simple.group(0)}'): a smaller, cheaper model may do it as well",
            "Try the smaller model in the same family (or a lower reasoning/effort setting) on your test cases with the A/B guard, and switch only if quality holds. "
            "RouteLLM reported over 2x cost cuts in some settings by routing easy queries to a weaker model.",
            source="RouteLLM, arXiv 2406.18665",
        ))

    order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: (order[f.severity], -(f.est_input_saving + 3 * f.est_output_saving)))
    return {
        "tokens": total,
        "safe_optimized_tokens": safe.tokens_after,
        "aggressive_optimized_tokens": aggr.tokens_after,
        "findings": [asdict(f) for f in findings],
    }


def render_report(result: dict, calls_per_day: int = 0, price_in: float = 0.0, price_out: float = 0.0) -> str:
    """Markdown report. Prices are per million tokens."""
    lines = ["# Prompt optimization report", ""]
    lines.append(f"- Prompt size: ~{result['tokens']} tokens (estimate unless a tokenizer was used)")
    lines.append(f"- After safe rewrites: ~{result['safe_optimized_tokens']} tokens")
    lines.append(f"- After aggressive rewrites: ~{result['aggressive_optimized_tokens']} tokens")
    tin = sum(f["est_input_saving"] for f in result["findings"] if f["id"] != "rules-aggressive")
    tout = sum(f["est_output_saving"] for f in result["findings"])
    if calls_per_day and (price_in or price_out):
        daily = calls_per_day * (tin * price_in + tout * price_out) / 1e6
        lines.append(f"- Rough upper bound if every finding is applied: ${daily:,.2f}/day, ${daily * 30:,.0f}/month "
                     f"({calls_per_day} calls/day). Savings overlap, so treat this as a ceiling and measure.")
    lines += ["", "## Findings", ""]
    if not result["findings"]:
        lines.append("Nothing obvious to cut. The prompt is already lean.")
    for i, f in enumerate(result["findings"], 1):
        sav = []
        if f["est_input_saving"]:
            sav.append(f"~{f['est_input_saving']} input tokens/call")
        if f["est_output_saving"]:
            sav.append(f"~{f['est_output_saving']} output tokens/call")
        lines.append(f"### {i}. [{f['severity']}] {f['title']}")
        if sav:
            lines.append(f"Estimated saving: {', '.join(sav)}")
        lines.append("")
        lines.append(f["detail"])
        for e in f["evidence"]:
            lines.append(f"- {e}")
        if f["source"]:
            lines.append(f"\nSource: {f['source']}")
        lines.append("")
    lines.append("Every change that rewrites meaning should pass an A/B test on real inputs before it ships.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Context compression: keep only what the question needs
# (query-aware extractive compression, in the spirit of LongLLMLingua's coarse
# document ranking and Selective Context's information scoring, done with
# BM25 statistics instead of a language model so it runs anywhere, offline)
# ---------------------------------------------------------------------------

_PROSE_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREV_END = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e|No|Fig|Inc|Ltd|Co|Gen|Gov|Lt|Col|Sgt|Mt|U\.S|U\.K)\.|\b[A-Z]\.)$")
_Q_TYPE = [
    (re.compile(r"(?i)\b(?:when|what year|which year|what date|how long ago|what century|what decade)\b"),
     re.compile(r"\b(?:1\d{3}|20\d{2}|\d{1,2}(?:st|nd|rd|th)|century|centuries|decade|year|years|BC|AD|BCE|CE|January|February|March|April|May|June|July|August|September|October|November|December)\b")),
    (re.compile(r"(?i)\b(?:how many|how much|what percentage|what percent|how far|how large|how big|how tall|how old|what number|what amount)\b"),
     re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion|percent)\b", re.I)),
    (re.compile(r"(?i)\b(?:who|whom|whose)\b"), re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")),
    (re.compile(r"(?i)\bwhere\b"), re.compile(r"\b(?:in|at|near|from)\s+[A-Z][a-z]+")),
]


def _split_sentences(par: str) -> List[str]:
    raw = _PROSE_SENT.split(par.strip())
    out: List[str] = []
    for piece in raw:
        if out and _ABBREV_END.search(out[-1]):
            out[-1] = out[-1] + " " + piece
        else:
            out.append(piece)
    return [x for x in out if x.strip()]


def _terms(s: str) -> List[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 1]


def _one_edit(a: str, b: str) -> bool:
    """True if a and b differ by one substitution, insertion, deletion or swap."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


@dataclass
class ContextResult:
    compressed: str
    tokens_before: int
    tokens_after: int
    kept_sentences: int
    total_sentences: int

    @property
    def saved_pct(self) -> float:
        return 100.0 * (self.tokens_before - self.tokens_after) / self.tokens_before if self.tokens_before else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["saved_pct"] = round(self.saved_pct, 1)
        return d


def compress_context(
    text: str,
    query: str = "",
    budget: Optional[int] = None,
    ratio: Optional[float] = None,
    counter: Callable[[str], int] = estimate_tokens,
    keep_order: bool = True,
    auto: float = 0.4,
) -> ContextResult:
    """Shrink documents, retrieved passages or notes to the sentences that matter.

    With a query (the user's question or task), sentences are ranked by BM25
    relevance plus answer-type cues (dates for "when", numbers for "how many"...).
    Without one, by information: rare terms, numbers and names, minus repetition.
    Keeps sentences until `budget` tokens (or `ratio` of the original) and returns
    them in original order. Code blocks and tables are kept whole when chosen.
    Headings and document labels are re-emitted above the sentences they cover.
    `auto` (default 0.4; 0 turns it off) stops early once the question's terms are
    covered and the next sentence scores below that share of the best one, so
    `budget` is a ceiling, not a target. Only used when there is a query.
    """
    import math as _m

    before = counter(text)
    if budget is None:
        budget = max(1, int(before * (ratio if ratio is not None else 0.5)))
    if before <= budget:
        return ContextResult(text, before, before, 0, 0)

    # Units: paragraphs -> sentences; fenced code and table rows stay whole.
    # Anchors: a paragraph's heading or document label ("## Pricing", "[doc 3]",
    # "Source 2:", "<doc id=2>") is not a unit; it is re-emitted before any kept
    # sentence it covers, so citations and section context survive.
    paras = re.split(r"\n\s*\n", text.strip())
    units: List[Tuple[int, int, str]] = []  # (para index, sentence index, text)
    anchor_of: Dict[int, str] = {}  # para index -> anchor text ("" = none)
    anchor_terms: Dict[int, List[str]] = {}
    current_anchor = ""
    for pi, par in enumerate(paras):
        lines = par.split("\n")
        own = ""
        if lines and _ANCHOR_LINE.match(lines[0]) and len(lines[0].split()) <= 15 and (len(lines) > 1 or _ANCHOR_LABEL.match(lines[0])):
            own = lines[0].strip()
            lines = lines[1:]
        elif lines:
            m = _ANCHOR_INLINE.match(lines[0])
            if m and len(lines[0]) > len(m.group(0)) + 10:
                own = m.group(0).strip()
                lines[0] = lines[0][m.end():]
        while lines and re.match(r"^\s*</[\w-]+>\s*$", lines[-1]):
            lines = lines[:-1]  # closing tags are re-added when emitting
        if own:
            current_anchor = own
        elif re.match(r"^\s*<[\w-]+", current_anchor or "") and re.search(r"</[\w-]+>\s*$", paras[pi - 1] if pi else ""):
            current_anchor = ""  # the tagged document ended in the previous paragraph
        anchor_of[pi] = current_anchor
        anchor_terms[pi] = _terms(current_anchor)
        if not lines:
            continue
        par = "\n".join(lines)
        if _FENCE.search(par) or re.search(r"(?m)^\s*\|.*\|\s*$", par):
            units.append((pi, 0, par))
            continue
        si = 0
        for line in lines:
            parts = _split_sentences(line) if len(line) > 80 else [line]
            for sent in parts:
                if sent.strip():
                    units.append((pi, si, sent.strip()))
                    si += 1
    n = len(units)
    toks = [_terms(u[2]) for u in units]
    df: Dict[str, int] = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    idf = {w: _m.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    avgdl = sum(len(t) for t in toks) / max(1, n)
    q = _terms(query)
    qset = set(q)
    # Typos and word forms in the question ("snowbaorder", "pleuobrachia"): map each
    # unknown query term to vocabulary words that share a 5-letter prefix or differ by one edit.
    vocab = set(df)
    for w in list(qset):
        if w in vocab or len(w) < 5:
            continue
        for v in vocab:
            if abs(len(v) - len(w)) <= 2 and (v[:5] == w[:5] or _one_edit(v, w)):
                qset.add(v)
    cues = [cue for qre, cue in _Q_TYPE if query and qre.search(query)]

    # Paragraph-level relevance (coarse stage): how much of the query each paragraph covers.
    para_terms: Dict[int, set] = {}
    for (pi, _, _), t in zip(units, toks):
        para_terms.setdefault(pi, set(anchor_terms.get(pi, ()))).update(t)
    para_score = {}
    for pi, ts in para_terms.items():
        para_score[pi] = sum(idf.get(w, 0) for w in qset & ts) if qset else 0.0
    top_para = max(para_score.values()) if para_score else 0.0

    scores = []
    for i, ((pi, si, sent), t) in enumerate(zip(units, toks)):
        tf: Dict[str, int] = {}
        for w in t:
            tf[w] = tf.get(w, 0) + 1
        if qset:
            k1, b = 1.2, 0.75
            dl = len(t) or 1
            sc = sum(idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / avgdl)) for w in qset if w in tf)
            if cues and sc > 0:
                sc *= 1.0 + 0.35 * sum(1 for c in cues if c.search(sent))
            if top_para > 0:
                sc += 0.6 * para_score[pi] / top_para * (1.0 if sc > 0 else 0.4)
        else:
            uniq = set(t)
            sc = sum(idf.get(w, 0) for w in uniq) / _m.sqrt(len(uniq) + 1)
            sc += 0.3 * len(re.findall(r"\d", sent)) ** 0.5 + 0.2 * len(re.findall(r"\b[A-Z][a-z]+", sent)) ** 0.5
            if si == 0:
                sc *= 1.15  # topic sentences
        scores.append(sc)

    if qset and n > 1:  # a sentence right next to a strong hit often holds the answer
        base = list(scores)
        for i in range(n):
            nb = [base[j] for j in (i - 1, i + 1) if 0 <= j < n and units[j][0] == units[i][0]]
            if nb:
                scores[i] += 0.25 * max(nb)
    cost = [counter(u[2]) + 1 for u in units]
    anchor_cost = {a: counter(a) + 1 for a in set(anchor_of.values()) if a}
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    chosen: List[int] = []
    used = 0
    kept_terms: List[set] = []
    paid: set = set()
    covered: set = set()
    q_weight = sum(idf.get(w, 0) for w in qset) or 1.0
    top = scores[order[0]] if order else 0.0
    for i in order:
        a = anchor_of.get(units[i][0], "")
        extra = anchor_cost.get(a, 0) if a and a not in paid else 0
        if used + cost[i] + extra > budget:
            continue
        t = set(toks[i])
        if t and any(len(t & k) / len(t) > 0.85 for k in kept_terms):
            continue  # near-duplicate of something already kept
        if auto and len(chosen) >= 2 and qset:
            # Adaptive stop: the question's terms are covered and the rest scores low.
            cov = sum(idf.get(w, 0) for w in covered & qset) / q_weight
            if cov >= 0.8 and scores[i] < auto * top:
                break
        chosen.append(i)
        used += cost[i] + extra
        if extra:
            paid.add(a)
        kept_terms.append(t)
        covered |= t | set(anchor_terms.get(units[i][0], ()))
        if used >= budget:
            break
    if not chosen:  # budget smaller than any sentence: hard-cut the best one
        best = order[0]
        words = units[best][2].split()
        cut = []
        for w in words:
            if counter(" ".join(cut + [w])) > budget:
                break
            cut.append(w)
        return ContextResult(" ".join(cut), before, counter(" ".join(cut)), 1, n)
    if keep_order:
        chosen.sort()
    out_lines: List[str] = []
    cur: List[str] = []
    last_pi = None
    last_anchor = ""
    open_tag = ""

    def flush():
        if cur:
            out_lines.append(" ".join(cur))
            cur.clear()

    for i in chosen:
        pi = units[i][0]
        a = anchor_of.get(pi, "")
        if pi != last_pi:
            flush()
            if a != last_anchor:
                if open_tag:
                    out_lines.append(f"</{open_tag}>")
                    open_tag = ""
                if a:
                    out_lines.append(a)
                    m = re.match(r"^\s*<([\w-]+)", a)
                    open_tag = m.group(1) if m and not a.rstrip().endswith("/>") else ""
                last_anchor = a
            last_pi = pi
        cur.append(units[i][2])
    flush()
    if open_tag:
        out_lines.append(f"</{open_tag}>")
    compressed = "\n".join(out_lines)
    return ContextResult(compressed, before, counter(compressed), len(chosen), n)


_LABEL_BODY = (
    r"\[[^\]\n]{1,40}\]\s*:?[^.!?\n]{0,60}|<[A-Za-z][\w-]*(?:\s[^>\n]*)?>"
    r"|(?:doc(?:ument)?|source|passage|article|chunk|result|context|reference|snippet)\s*#?\s*\d+\b[^.!?\n]{0,60}"
)
_ANCHOR_LABEL = re.compile(r"^\s*(?:" + _LABEL_BODY + r")\s*$", re.I)
_ANCHOR_LINE = re.compile(r"^\s*(?:#{1,6}\s+\S.*|[A-Z][^.!?\n]{0,70}:|" + _LABEL_BODY + r")\s*$", re.I)
_ANCHOR_INLINE = re.compile(
    r"^\s*(?:\[[^\]\n]{1,30}\]|(?:doc(?:ument)?|source|passage|chunk|result)\s*#?\s*\d+\s*[:.)\]-])\s*", re.I
)

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _prune_json(obj, max_items: int):
    if isinstance(obj, dict):
        return {k: _prune_json(v, max_items) for k, v in obj.items() if v not in (None, "", [], {})}
    if isinstance(obj, list):
        items = [_prune_json(v, max_items) for v in obj[:max_items]]
        if len(obj) > max_items:
            items.append(f"...(+{len(obj) - max_items} more)")
        return items
    return obj


def _scalar(v) -> str:
    if isinstance(v, _ListCell):
        return json.dumps("|".join(_scalar(z) for z in v), ensure_ascii=False) if not v or any(
            "|" in str(z) for z in v) else "|".join(_scalar(z) for z in v)
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return json.dumps(v)
    s = str(v)
    if s == "" or re.search(r'[,\n"]|^\s|\s$|^(?:true|false|null|-?\d[\d.eE+-]*)$', s):
        return json.dumps(s, ensure_ascii=False)
    return s


def _flat_row(x: dict):
    """One level of nested objects becomes dotted columns ("owner.login"); None if deeper."""
    out = {}
    for k, y in x.items():
        if isinstance(y, dict):
            for k2, z in y.items():
                if isinstance(z, (dict, list)):
                    return None
                out[f"{k}.{k2}"] = z
        elif isinstance(y, list):
            if any(isinstance(z, (dict, list)) for z in y):
                return None
            out[k] = _ListCell(y)
        else:
            out[k] = y
    return out


class _ListCell(list):
    """A short list of scalars inside a table cell, written as a|b|c."""


def _table_cols(v):
    """Columns for a table form of list v, or None. Rows may miss a few columns
    (empty JSON fields were dropped); a missing cell is written as nothing."""
    if not (isinstance(v, list) and len(v) >= 2 and all(isinstance(x, dict) and x for x in v)):
        return None
    rows = [_flat_row(x) for x in v]
    if any(r is None for r in rows):
        return None
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    if any(len(r) < 0.8 * len(cols) for r in rows):
        return None
    return cols, rows


def _is_table(v) -> bool:
    return _table_cols(v) is not None


def _encode_compact(v, key: str = "", indent: int = 0) -> List[str]:
    """JSON as indented key: value lines, with uniform arrays of flat objects as
    one header plus one comma-separated row each (idea from TOON, own format)."""
    pad = "  " * indent
    head = f"{pad}{key}" if key else pad
    more = v[-1] if isinstance(v, list) and v and isinstance(v[-1], str) and v[-1].startswith("...(+") else None
    if more is not None and _is_table(v[:-1]):
        return _encode_compact(v[:-1], key, indent) + [pad + "  " + more]
    tc = _table_cols(v)
    if tc:
        cols, rows = tc
        return [f"{head}[{len(v)}]{{{','.join(cols)}}}:"] + [
            pad + "  " + ",".join(_scalar(r[c]) if c in r else "" for c in cols) for r in rows]
    if isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
        return [f"{head}[{len(v)}]: " + ",".join(_scalar(x) for x in v)]
    if isinstance(v, dict):
        lines = [f"{head}:"] if key else []
        for k, x in v.items():
            if isinstance(x, (dict, list)):
                lines += _encode_compact(x, str(k), indent + (1 if key else 0))
            else:
                lines.append(f"{pad}{'  ' if key else ''}{k}: {_scalar(x)}")
        return lines
    if isinstance(v, list):
        lines = [f"{head}[{len(v)}]:"] if key else [f"[{len(v)}]:"]
        for x in v:
            sub = _encode_compact(x, "", indent + 2) if isinstance(x, (dict, list)) else [_scalar(x)]
            if sub:
                sub[0] = pad + "  - " + sub[0].strip()
            lines += sub
        return lines
    return [f"{head}: {_scalar(v)}" if key else pad + _scalar(v)]


def compact_json(obj, counter: Callable[[str], int] = estimate_tokens) -> str:
    """The smaller of minified JSON and the table form, by token count."""
    mini = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    try:
        table = "\n".join(_encode_compact(obj))
    except Exception:
        return mini
    return table if counter(table) < counter(mini) * 0.95 else mini


def slim_tool_output(text: str, max_items: int = 20, max_lines: int = 60, fmt: str = "auto",
                     counter: Callable[[str], int] = estimate_tokens) -> str:
    """Shrink tool results, API responses and logs before they enter a prompt
    (in the spirit of rtk's command-output filters): drop empty JSON fields, cap long
    arrays, write uniform arrays as tables when that is smaller (fmt="auto"; "json"
    keeps minified JSON), strip colour codes, fold runs of similar lines keeping the
    first and last, keep errors."""
    raw = text.strip()
    try:
        obj = _prune_json(json.loads(raw), max_items)
        if fmt == "json":
            return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        return compact_json(obj, counter)
    except (ValueError, TypeError):
        pass
    lines = [_ANSI.sub("", l).rstrip() for l in raw.splitlines()]
    folded: List[str] = []
    run: List[str] = []
    prev_key = None

    def close_run():
        if len(run) >= 3:
            folded.append(f"  ...({len(run) - 2} similar lines)")
            folded.append(run[-1])
        elif len(run) == 2:
            folded.append(run[-1])

    for line in lines:
        key = re.sub(r"\d+", "#", line.strip())
        if key == prev_key:
            run.append(line)
            continue
        close_run()
        folded.append(line)
        run, prev_key = [line], key
    close_run()
    folded = [l for l in folded if l.strip()]
    if len(folded) <= max_lines:
        return "\n".join(folded)
    important = re.compile(r"(?i)\b(?:error|exception|fail(?:ed|ure)?|fatal|panic|warn(?:ing)?|traceback|assert)\b")
    head, tail = folded[: max_lines // 3], folded[-max_lines // 3:]
    middle = [l for l in folded[max_lines // 3: -max_lines // 3] if important.search(l)][: max_lines // 3]
    skipped = len(folded) - len(head) - len(tail) - len(middle)
    return "\n".join(head + middle + [f"...({skipped} lines skipped)"] + tail)


_PY_DEF = re.compile(r"^(\s*)(?:async\s+def|def|class)\s+\w+")
_BRACE_DEF = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:public|private|protected|internal|static|async|override|virtual|final|abstract|inline|unsafe|pub(?:\([^)]*\))?|\s)*"
    r"(?:function\*?\s+\w+|fn\s+\w+|func\s+(?:\([^)]*\)\s*)?\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>"
    r"|[\w<>\[\],.?*&:\s]+\s+\w+\s*\([^;{}]*\)\s*(?:const\s*)?(?:->\s*[^{]+|:\s*[^{=]+|throws\s+[\w., ]+)?"
    r"|\w+\s*\([^;{}]*\)\s*(?::\s*[^{=]+)?)\s*\{\s*$"
)


def code_outline(code: str, query: str = "", keep_matching: bool = True) -> str:
    """Code as an outline: signatures, classes, imports and docstring first lines stay;
    function bodies become "..." unless they mention a query term (idea from
    DevProjex, llmtrim and codemap: an agent that needs a body can read the file)."""
    q = set(_terms(query)) if keep_matching else set()
    lines = code.split("\n")
    out: List[str] = []
    i = 0
    py = sum(1 for l in lines if _PY_DEF.match(l)) >= sum(1 for l in lines if _BRACE_DEF.match(l))
    while i < len(lines):
        line = lines[i]
        if py and _PY_DEF.match(line):
            ind = len(_PY_DEF.match(line).group(1))
            j = i
            while j < len(lines) and not lines[j].rstrip().endswith(":"):
                j += 1  # multi-line signature
            out.extend(lines[i:j + 1])
            k = j + 1
            body = []
            while k < len(lines) and (not lines[k].strip() or len(lines[k]) - len(lines[k].lstrip()) > ind):
                body.append(lines[k])
                k += 1
            is_class = line.lstrip().startswith("class")
            if is_class:
                i = j + 1  # walk into the class body to outline its methods
                continue
            if q and q & set(_terms("\n".join(body))):
                out.extend(body)
            else:
                first = next((b for b in body if b.strip()), "")
                pad = " " * (ind + 4)
                if re.match(r'\s*(?:[rubf]*"""|[rubf]*\'\'\')', first):
                    doc = first.strip().strip("\"'rubf")
                    out.append(f'{pad}"""{doc.split(". ")[0][:100]}"""' if doc else pad + "...")
                out.append(pad + "...")
            i = k
            continue
        if not py and _BRACE_DEF.match(line):
            depth = line.count("{") - line.count("}")
            k = i + 1
            body = []
            while k < len(lines) and depth > 0:
                depth += lines[k].count("{") - lines[k].count("}")
                body.append(lines[k])
                k += 1
            if q and q & set(_terms("\n".join(body))):
                out.append(line)
                out.extend(body)
            else:
                out.append(line.rstrip() + " ... }")
            i = k
            continue
        out.append(line)
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


_TURN = re.compile(r"(?im)^(user|human|customer|assistant|ai|bot|agent|system)\s*:\s*")


def compress_history(history, query: str = "", budget: Optional[int] = None, keep_last: int = 2,
                     counter: Callable[[str], int] = estimate_tokens):
    """Shorten a conversation: keep the last `keep_last` turns word for word and
    reduce older turns to the sentences most related to the current question.
    Accepts a list of {"role", "content"} dicts or "User: ... / Assistant: ..." text;
    returns the same shape."""
    as_text = isinstance(history, str)
    if as_text:
        parts = _TURN.split(history.strip())
        msgs = []
        if parts and parts[0].strip():
            msgs.append({"role": "note", "content": parts[0].strip()})
        for i in range(1, len(parts) - 1, 2):
            msgs.append({"role": parts[i], "content": parts[i + 1].strip()})
    else:
        msgs = [dict(m) for m in history]
    total = sum(counter(m["content"]) for m in msgs)
    if budget is None:
        budget = total // 2
    if total <= budget or len(msgs) <= keep_last:
        return history
    recent = msgs[-keep_last:]
    older = msgs[:-keep_last]
    # Drop older messages repeated later word for word, and older tool results
    # superseded by a later call to the same tool (prompt-pruning-layer, sqz).
    later = set()
    tool_seen = set()
    kept_older = []
    for m in reversed(older + recent):
        c = m["content"].strip()
        tkey = None
        if m.get("role") in ("tool", "function"):
            tkey = m.get("name") or m.get("tool_call_id_name") or c.split("\n", 1)[0][:80]
        if m in recent:
            later.add(c)
            if tkey:
                tool_seen.add(tkey)
            continue
        if c in later or (tkey and tkey in tool_seen):
            continue
        later.add(c)
        if tkey:
            tool_seen.add(tkey)
        kept_older.append(m)
    older = list(reversed(kept_older))
    left = max(0, budget - sum(counter(m["content"]) for m in recent))
    older_total = sum(counter(m["content"]) for m in older) or 1
    out = []
    for m in older:
        share = int(left * counter(m["content"]) / older_total)
        if share < 8:
            continue  # nothing useful fits: drop the turn
        c = compress_context(m["content"], query or recent[-1]["content"], budget=share, counter=counter)
        out.append({"role": m["role"], "content": c.compressed})
    out += recent
    if as_text:
        return "\n".join((f"{m['role']}: " if m["role"] != "note" else "") + m["content"] for m in out)
    return out


@dataclass
class SlimResult:
    prompt: str
    tokens_before: int
    tokens_after: int
    query: str
    parts: List[Dict] = field(default_factory=list)
    check: Optional[dict] = None

    @property
    def saved_pct(self) -> float:
        return 100.0 * (self.tokens_before - self.tokens_after) / self.tokens_before if self.tokens_before else 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["saved_pct"] = round(self.saved_pct, 1)
        return d


_CONTEXT_TAGS = r"documents?|context|data|sources?|search_results?|passages?|articles?|transcript|knowledge|reference|retrieved|notes?|kb"
_HISTORY_TAGS = r"history|conversation|chat_history|chat|messages|dialogue"
_TOOL_TAGS = r"tool_output|tool_result|tool_results|function_result|logs?|output|api_response|observation"
_CODE_TAGS = r"code|file|files|source_code|codebase|repo|repository"
_SEGMENT = re.compile(
    r"<(?P<tag>(?:" + _CONTEXT_TAGS + "|" + _HISTORY_TAGS + "|" + _TOOL_TAGS + "|" + _CODE_TAGS + r"))(?P<attrs>\b[^>]*)>(?P<body>[\s\S]*?)</(?P=tag)\s*>",
    re.I,
)


def _find_query(text: str) -> str:
    m = list(re.finditer(r"(?im)^\s*(?:\w+\s+)?(?:question|query|task|request|ask)\s*:\s*(.+)$", text))
    for mm in reversed(m):
        if not re.fullmatch(r"\s*\{\{?\s*\w+\s*\}?\}\s*", mm.group(1)):
            return mm.group(1).strip()
    tail = _SEGMENT.sub(" ", text)[-600:]
    qs = re.findall(r"[^.!?\n]{8,}\?", tail)
    return qs[-1].strip() if qs else ""


def _prune_examples(text: str, keep: int = 3) -> Tuple[str, int]:
    """Keep at most `keep` few-shot examples, preferring different labels."""
    pat = re.compile(r"(?ims)(^[ \t]*(?:example\s*\d*\s*:\s*\n)?[ \t]*(?:email|input|text|review|ticket|q|question|user)\s*:[^\n]*\n[ \t]*(?:category|label|output|answer|a|sentiment|intent|class)\s*:\s*([^\n]*)\n?)")
    blocks = list(pat.finditer(text))
    filled = [b for b in blocks if b.group(2).strip() and not re.match(r"\s*\{", b.group(2))]
    if len(filled) <= keep:
        return text, 0
    chosen, labels = [], set()
    for b in filled:  # first pass: one per label
        lab = b.group(2).strip().lower()
        if lab not in labels and len(chosen) < keep:
            chosen.append(b)
            labels.add(lab)
    for b in filled:
        if len(chosen) >= keep:
            break
        if b not in chosen:
            chosen.append(b)
    drop = [b for b in filled if b not in chosen]
    for b in sorted(drop, key=lambda b: -b.start()):
        text = text[: b.start()] + text[b.end():]
    return re.sub(r"\n{3,}", "\n\n", text), len(drop)


# One line added at the very end of a prompt (after the question, so cached prefixes
# still match) to shorten answers. Output tokens cost several times input tokens, and
# a 2026 study of 9 models found output compression 1.7x cheaper on average where
# input compression of the question raised cost (CAVEWOMAN). Wording is promptslim's own.
ANSWER_STYLES = {
    "short": "Answer briefly. No preamble; don't restate the question.",
    "terse": "Answer tersely: no preamble, no restating, fragments OK. Keep code, numbers, names, citations and warnings exact.",
    "keywords": "Answer with the key words or number only, then citations if asked. Keep code and warnings exact.",
}


def slim(text: str, query: str = "", budget: Optional[int] = None, level: str = "max",
         max_examples: Optional[int] = 3, counter: Callable[[str], int] = estimate_tokens,
         auto: float = 0.4, answer: str = "") -> SlimResult:
    """Shrink a whole prompt toward a token budget, part by part:
    instructions get the rule rewrite, <documents>/<context> blocks keep only what the
    question needs, <history> keeps recent turns and the relevant older lines,
    <tool_output>/<logs> are filtered, and few-shot examples are cut to `max_examples`."""
    before = counter(text)
    query = query or _find_query(text)
    parts: List[Dict] = []
    segs = list(_SEGMENT.finditer(text))
    holder = text
    bodies = []
    for i, m in enumerate(reversed(segs)):
        idx = len(segs) - 1 - i
        holder = holder[: m.start("body")] + f"\x03SEG{idx}\x03" + holder[m.end("body"):]
    for idx, m in enumerate(segs):
        tag = m.group("tag").lower()
        kind = ("history" if re.fullmatch(_HISTORY_TAGS, tag) else "tool" if re.fullmatch(_TOOL_TAGS, tag)
                else "code" if re.fullmatch(_CODE_TAGS, tag) else "context")
        bodies.append((kind, tag, m.group("body")))
    # 1. instructions (everything outside the segments)
    instr = holder
    removed_examples = 0
    if max_examples is not None and level == "max":
        instr, removed_examples = _prune_examples(instr, max_examples)
    # The question itself stays word for word: compressing it makes models answer
    # longer and worse (CAVEWOMAN, EMNLP 2026), and it is usually a few tokens.
    q_text = query if query and len(query) >= 8 and query in instr else ""
    if q_text:
        instr = instr.replace(q_text, "\x03QRY\x03")
    strip_marks = lambda t: re.sub(r"\x03SEG\d+\x03", "", t.replace("\x03QRY\x03", q_text))
    original_instr = strip_marks(instr)  # after example pruning, which is reported separately
    # Fall back level by level if a rewrite would lose a rule (checked, not assumed).
    ladder = [lv for lv in ("max", "aggressive", "safe") if lv in LEVELS and
              (lv == level or list(LEVELS).index(lv) < list(LEVELS).index(level))]
    ladder = sorted(ladder, key=lambda lv: -list(LEVELS).index(lv))
    level_used, instr_out, chk = "none", holder, None
    for lv in ladder:
        cand = optimize(instr, lv, counter).optimized
        c = check_preservation(original_instr, strip_marks(cand))
        if c.passed:
            level_used, instr_out, chk = lv, cand, c
            break
    if chk is None:  # nothing passed: keep the instructions as they were
        instr_out = instr
        chk = check_preservation(original_instr, original_instr)
    instr_out = instr_out.replace("\x03QRY\x03", q_text)
    parts.append({"part": "instructions", "before": counter(re.sub(r"\x03SEG\d+\x03", "", holder)),
                  "after": counter(re.sub(r"\x03SEG\d+\x03", "", instr_out)), "examples_removed": removed_examples,
                  "level": level_used})
    # 2. segments
    seg_before = [counter(b) for _, _, b in bodies]
    fixed = counter(re.sub(r"\x03SEG\d+\x03", "", instr_out))
    # Context keeps at least half the budget: dropping the facts a question needs costs
    # more quality than a few extra instruction tokens. The result can then run over
    # budget, which the report shows (the AI rewrite in the skill closes that gap).
    room = None if budget is None else max(budget - fixed, budget // 2)
    total_seg = sum(seg_before) or 1
    new_bodies = []
    for (kind, tag, body), nb in zip(bodies, seg_before):
        share = None if room is None else max(1, int(room * nb / total_seg))
        if kind == "tool":
            out = slim_tool_output(body)
            if share is not None and counter(out) > share:
                out = compress_context(out, query, budget=share, counter=counter).compressed
        elif kind == "code":
            out = body if share is None or counter(body) <= share else code_outline(body, query)
        elif kind == "history":
            out = compress_history(body, query, budget=share if share is not None else nb // 2, counter=counter)
        else:
            out = compress_context(body, query, budget=share, ratio=None if share else 0.35, counter=counter,
                                   auto=auto).compressed
        lead = "\n" if body.startswith("\n") else ""
        trail = "\n" if body.endswith("\n") else ""
        new_bodies.append(lead + out.strip() + trail)
        parts.append({"part": f"<{tag}> ({kind})", "before": nb, "after": counter(out)})
    result = re.sub(r"\x03SEG(\d+)\x03", lambda m: new_bodies[int(m.group(1))], instr_out)
    if answer:
        if answer not in ANSWER_STYLES:
            raise ValueError(f"answer must be one of {sorted(ANSWER_STYLES)}")
        result = result.rstrip() + "\n" + ANSWER_STYLES[answer] + "\n"
        parts.append({"part": f"answer style ({answer})", "before": 0, "after": counter(ANSWER_STYLES[answer])})
    chk = check_preservation(original_instr, re.sub(r"\x03SEG\d+\x03", "", instr_out)).to_dict()
    return SlimResult(result, before, counter(result), query, parts, chk)


# ---------------------------------------------------------------------------
# Project scan: find the prompts in a codebase and rank them by size
# ---------------------------------------------------------------------------

_SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "env", ".env", "__pycache__", ".promptslim",
    "dist", "build", "out", ".next", ".nuxt", "target", ".tox", ".mypy_cache", ".pytest_cache", "site-packages",
    "coverage", ".idea", ".gradle", "vendor",
}
# Instruction files that AI tools load into every session.
_ALWAYS_LOADED = {
    "claude.md", "agents.md", "gemini.md", ".cursorrules", ".windsurfrules", "copilot-instructions.md",
    "claude.local.md", "conventions.md",
}
_PROMPT_EXT = {".prompt", ".prompty", ".j2", ".jinja", ".jinja2", ".hbs", ".mustache", ".tmpl", ".txt", ".md", ".yaml", ".yml"}
_PROMPT_DIRS = {"prompts", "prompt", "templates", "instructions", "agents", "system_prompts", "system-prompts", "personas", "rules"}
_PROMPT_NAME = re.compile(r"(?i)(?:prompt|system|instruction|persona|template|preamble|guideline|rules?)")
_PROMPT_WORDS = re.compile(
    r"(?i)\b(?:you are|you will|your (?:task|job|goal|role)|act as|respond|reply|answer|do not|don't|never|always|"
    r"return (?:only|the|a|json)|output|assistant|instructions?|the user|step by step|format)\b"
)
_CODE_EXT = {".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"}
_KEY_NAMES = re.compile(r"(?i)^(?:system|system_prompt|systemprompt|prompt|prompt_template|instructions?|template|preamble|persona|content|developer)$|prompt|instruction")
_OWN_FILES = {"prompt-optimizer.md", "prompt-optimizer.agent.md"}


def _looks_like_prompt(text: str, named: bool) -> bool:
    words = len(_PROMPT_WORDS.findall(text))
    if named:
        return len(text) >= 40 and (words >= 1 or len(text) >= 200)
    return len(text) >= 200 and words >= 2 and not re.search(r"(?i)^\s*(?:select|insert|update|delete|<!doctype|<html|<div|\{|\[)", text)


def _py_strings(src: str) -> List[Tuple[int, str, str]]:
    """(line, name, text) for string literals in Python source that look like prompts."""
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []

    def text_of(node) -> Optional[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):  # f-string: keep {placeholders}
            parts = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                else:
                    try:
                        parts.append("{" + ast.unparse(v.value) + "}")
                    except Exception:
                        parts.append("{...}")
            return "".join(parts)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            a, b = text_of(node.left), text_of(node.right)
            return a + b if a is not None and b is not None else None
        return None

    found: Dict[int, Tuple[int, str, str]] = {}

    def add(node, name: str) -> None:
        t = text_of(node)
        if t is not None and _looks_like_prompt(t, bool(_KEY_NAMES.search(name or ""))):
            found.setdefault(id(node), (node.lineno, name or "(string)", t))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            name = next((t.id if isinstance(t, ast.Name) else getattr(t, "attr", "") for t in targets), "")
            if node.value is not None:
                add(node.value, name)
        elif isinstance(node, ast.keyword) and node.arg:
            add(node.value, node.arg)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    add(v, k.value)
        elif isinstance(node, ast.Return) and node.value is not None:
            add(node.value, "return")
    for node in ast.walk(tree):  # long unnamed strings (docstrings excluded)
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and id(node) not in found:
            t = text_of(node)
            if t and _looks_like_prompt(t, False):
                found[id(node)] = (getattr(node, "lineno", 0), "(string)", t)
    # Bare string statements (docstrings, attribute docs) are never sent to a model.
    docstrings = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, (ast.Constant, ast.JoinedStr))}
    return sorted(v for k, v in found.items() if k not in docstrings)


_JS_STRING = re.compile(r"`(?:\\[\s\S]|\$\{[^}]*\}|[^`\\])*`|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'")


def _js_strings(src: str) -> List[Tuple[int, str, str]]:
    out = []
    for m in _JS_STRING.finditer(src):
        raw = m.group(0)
        body = raw[1:-1]
        if raw[0] != "`":
            body = body.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'")
        before = src[max(0, m.start() - 60): m.start()]
        km = re.search(r"([A-Za-z_$][\w$]*)\s*[:=]\s*(?:\(?\s*)?$", before)
        name = km.group(1) if km else ""
        if _looks_like_prompt(body, bool(name and _KEY_NAMES.search(name))):
            out.append((src.count("\n", 0, m.start()) + 1, name or "(string)", body))
    return out


@dataclass
class FoundPrompt:
    path: str
    line: int
    kind: str  # always-loaded / prompt-file / code-string
    name: str
    tokens: int
    safe_saving: int
    aggressive_saving: int
    top_findings: List[str]
    preview: str


def scan_project(root: str, counter: Callable[[str], int] = estimate_tokens, max_files: int = 20000) -> List[FoundPrompt]:
    """Find prompts in a project: instruction files tools load every session,
    prompt/template files, and prompt-like strings in Python/JS/TS code."""
    import os

    results: List[FoundPrompt] = []
    seen_files = 0
    root = os.path.abspath(root)
    skill_parts = {"skills"}

    def record(path: str, line: int, kind: str, name: str, text: str) -> None:
        if not text.strip():
            return
        a = analyze(text, counter)
        skip = {"routing"} | ({"cache-breaker", "cache-enable"} if a["tokens"] < 512 else set())
        if kind == "always-loaded":
            skip |= {"output-shape", "verbose-output"}  # instructions for a tool, not a single answer
        top = [f["id"] for f in a["findings"]
               if f["severity"] in ("high", "medium") and not f["id"].startswith("rules-") and f["id"] not in skip][:3]
        results.append(FoundPrompt(
            os.path.relpath(path, root).replace("\\", "/"), line, kind, name, a["tokens"],
            a["tokens"] - a["safe_optimized_tokens"], a["tokens"] - a["aggressive_optimized_tokens"], top,
            re.sub(r"\s+", " ", text.strip())[:80],
        ))

    for dirpath, dirnames, filenames in os.walk(root):
        parts = set(os.path.relpath(dirpath, root).replace("\\", "/").split("/"))
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info"))
        if parts & skill_parts:  # installed skills (ours and others) are tool docs, not app prompts
            dirnames[:] = []
            continue
        for fn in sorted(filenames):
            seen_files += 1
            if seen_files > max_files:
                return sorted(results, key=lambda r: -r.tokens)
            path = os.path.join(dirpath, fn)
            low = fn.lower()
            ext = os.path.splitext(low)[1]
            if low in _OWN_FILES:
                continue
            try:
                if os.path.getsize(path) > 1_000_000:
                    continue
                if ext not in _CODE_EXT and ext not in _PROMPT_EXT and low not in _ALWAYS_LOADED:
                    continue
                with open(path, encoding="utf-8") as fh:
                    text = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            rel_parts = set(p.lower() for p in os.path.relpath(path, root).replace("\\", "/").split("/")[:-1])
            if low in _ALWAYS_LOADED or (low.endswith(".md") and rel_parts & {"agents", "rules"} and rel_parts & {".claude", ".github", ".cursor", ".windsurf"}):
                record(path, 1, "always-loaded", fn, text)
            elif ext in _CODE_EXT:
                for line, name, body in (_py_strings(text) if ext == ".py" else _js_strings(text)):
                    record(path, line, "code-string", name, body)
            elif ext in (".prompt", ".prompty", ".j2", ".jinja", ".jinja2", ".hbs", ".mustache", ".tmpl") or (
                (rel_parts & _PROMPT_DIRS or _PROMPT_NAME.search(fn)) and _looks_like_prompt(text, True)
            ):
                if low in ("readme.md", "changelog.md", "license.md", "contributing.md"):
                    continue
                record(path, 1, "prompt-file", fn, text)
    return sorted(results, key=lambda r: -r.tokens)


def render_scan(found: List[FoundPrompt], top: int = 30) -> str:
    if not found:
        return "No prompts found. Point the scan at the folder that holds your prompts or the code that calls the model.\n"
    lines = [f"Found {len(found)} prompt(s), ~{sum(f.tokens for f in found)} tokens in total (estimate). Largest first:", "",
             "| # | Where | Kind | Tokens | Safe cut | Main levers |", "|---|---|---|---|---|---|"]
    for i, f in enumerate(found[:top], 1):
        where = f"{f.path}:{f.line}" + (f" ({f.name})" if f.name and f.kind == "code-string" else "")
        lines.append(f"| {i} | {where} | {f.kind} | {f.tokens} | -{f.safe_saving} | {', '.join(f.top_findings) or '-'} |")
    if len(found) > top:
        lines.append(f"\n...and {len(found) - top} more (use --json for all).")
    lines.append("\n'always-loaded' files are added to every session of the tool that reads them, so each token there costs on every chat.")
    return "\n".join(lines) + "\n"


def unified_diff(a: str, b: str) -> str:
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), "original", "optimized"))


# ---------------------------------------------------------------------------
# Standalone CLI (offline commands only)
# ---------------------------------------------------------------------------

def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="promptslim", description="Offline prompt optimizer (no model needed).")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count", help="estimate tokens")
    c.add_argument("file")
    o = sub.add_parser("optimize", help="deterministic rewrite + preservation check")
    o.add_argument("file")
    o.add_argument("--level", choices=sorted(LEVELS), default="safe")
    o.add_argument("--out")
    o.add_argument("--diff", action="store_true")
    o.add_argument("--json", action="store_true")
    k = sub.add_parser("check", help="preservation check between two prompts")
    k.add_argument("original")
    k.add_argument("optimized")
    sl = sub.add_parser("slim", help="shrink a whole prompt toward a token budget (instructions, documents, history, tool output)")
    sl.add_argument("file")
    sl.add_argument("--budget", type=int, help="target tokens for the whole prompt")
    sl.add_argument("--query", default="", help="the question/task; found automatically if omitted")
    sl.add_argument("--level", choices=sorted(LEVELS), default="max")
    sl.add_argument("--keep-examples", type=int, default=3)
    sl.add_argument("--fill", action="store_true", help="use the whole budget (default stops early once the question is covered)")
    sl.add_argument("--answer", choices=["", "short", "terse", "keywords"], default="", help="add one line at the end that shortens answers (output tokens)")
    sl.add_argument("--out")
    sl.add_argument("--json", action="store_true")
    cx = sub.add_parser("context", help="keep only the sentences of a document that a question needs")
    cx.add_argument("file")
    cx.add_argument("--query", default="")
    cx.add_argument("--budget", type=int)
    cx.add_argument("--ratio", type=float)
    cx.add_argument("--fill", action="store_true", help="use the whole budget (default stops early once the question is covered)")
    to = sub.add_parser("tool-output", help="shrink JSON, logs or command output before it goes into a prompt")
    to.add_argument("file")
    to.add_argument("--max-items", type=int, default=20)
    to.add_argument("--max-lines", type=int, default=60)
    to.add_argument("--format", choices=["auto", "json"], default="auto", help="auto writes uniform JSON arrays as tables when smaller")
    ol = sub.add_parser("outline", help="code as signatures and docstrings; bodies kept only where they match --query")
    ol.add_argument("file")
    ol.add_argument("--query", default="")
    sc = sub.add_parser("scan", help="find the prompts in a project and rank them by size")
    sc.add_argument("folder", nargs="?", default=".")
    sc.add_argument("--json", action="store_true")
    sc.add_argument("--top", type=int, default=30)
    a = sub.add_parser("analyze", help="find token waste and cost levers")
    a.add_argument("file")
    a.add_argument("--provider", default="other", choices=sorted(CACHE_FACTS))
    a.add_argument("--report")
    a.add_argument("--calls-per-day", type=int, default=0)
    a.add_argument("--price-in", type=float, default=0.0, help="$ per 1M input tokens")
    a.add_argument("--price-out", type=float, default=0.0, help="$ per 1M output tokens")
    a.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "count":
        print(estimate_tokens(_read(args.file)))
        return 0
    if args.cmd == "optimize":
        res = optimize(_read(args.file), args.level)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(res.optimized)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.check["passed"] else 2
        if not args.out:
            print(res.optimized)
            print("-" * 40, file=sys.stderr)
        if args.diff:
            print(unified_diff(res.original, res.optimized), file=sys.stderr)
        print(f"tokens (est.): {res.tokens_before} -> {res.tokens_after} (-{res.saved}, {res.saved_pct:.1f}%)", file=sys.stderr)
        print(f"rules: {res.applied}", file=sys.stderr)
        chk = res.check
        print(f"preservation check: {'PASS' if chk['passed'] else 'FAIL'}", file=sys.stderr)
        for kind, items in chk["missing"].items():
            print(f"  missing {kind}: {items}", file=sys.stderr)
        for w in chk["warnings"]:
            print(f"  warning: {w}", file=sys.stderr)
        return 0 if chk["passed"] else 2
    if args.cmd == "check":
        r = check_preservation(_read(args.original), _read(args.optimized))
        print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False))
        return 0 if r.passed else 2
    if args.cmd == "slim":
        r = slim(_read(args.file), args.query, args.budget, args.level, args.keep_examples, auto=0.0 if args.fill else 0.4, answer=args.answer)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(r.prompt)
        if args.json:
            print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False))
            return 0
        if not args.out:
            print(r.prompt)
            print("-" * 40, file=sys.stderr)
        print(f"tokens (est.): {r.tokens_before} -> {r.tokens_after} (-{r.saved_pct:.1f}%)"
              + (f", budget {args.budget}" + (" (over: rewrite the instructions with the skill's AI step)" if r.tokens_after > args.budget * 1.05 else "") if args.budget else ""), file=sys.stderr)
        if r.query:
            print(f"question used for documents: {r.query[:100]}", file=sys.stderr)
        for part in r.parts:
            print(f"  {part['part']}: {part['before']} -> {part['after']}" + (f", {part['examples_removed']} example(s) removed" if part.get("examples_removed") else ""), file=sys.stderr)
        print(f"instruction preservation check: {'PASS' if r.check['passed'] else 'FAIL ' + str(r.check['missing'])}", file=sys.stderr)
        return 0 if r.check["passed"] else 2
    if args.cmd == "context":
        r = compress_context(_read(args.file), args.query, args.budget, args.ratio, auto=0.0 if args.fill else 0.4)
        print(r.compressed)
        print(f"tokens (est.): {r.tokens_before} -> {r.tokens_after} (-{r.saved_pct:.1f}%), kept {r.kept_sentences}/{r.total_sentences} sentences", file=sys.stderr)
        return 0
    if args.cmd == "tool-output":
        t = _read(args.file)
        out = slim_tool_output(t, args.max_items, args.max_lines, fmt=args.format)
        print(out)
        print(f"tokens (est.): {estimate_tokens(t)} -> {estimate_tokens(out)}", file=sys.stderr)
        return 0
    if args.cmd == "outline":
        t = _read(args.file)
        out = code_outline(t, args.query)
        print(out)
        print(f"tokens (est.): {estimate_tokens(t)} -> {estimate_tokens(out)}", file=sys.stderr)
        return 0
    if args.cmd == "scan":
        found = scan_project(args.folder)
        if args.json:
            print(json.dumps([asdict(f) for f in found], indent=2, ensure_ascii=False))
        else:
            print(render_scan(found, args.top))
        return 0
    if args.cmd == "analyze":
        r = analyze(_read(args.file), provider=args.provider)
        if args.json:
            print(json.dumps(r, indent=2, ensure_ascii=False))
            return 0
        rep = render_report(r, args.calls_per_day, args.price_in, args.price_out)
        if args.report:
            with open(args.report, "w", encoding="utf-8") as fh:
                fh.write(rep)
            print(f"report written to {args.report}")
        else:
            print(rep)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
