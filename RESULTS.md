# Sample results

## Round 7 (v0.8.0): ideas from 31 other optimizers

Same keyless SQuAD 2.0 test as round 6, held-out questions 0-100.

| Part | v0.7.0 | v0.8.0 | What changed |
|---|---|---|---|
| Documents, budget 150 | 1,093 -> 141 tokens, answer kept 96% | 1,093 -> 108 (90% cut), 96% | stops once the question is covered |
| Documents, budget 250 | 1,093 -> 238, 99% | 1,093 -> 133 (88% cut), 98% | same |
| Labelled documents (`[doc N]`, `Source N:`, `<doc>`), answer under the right label | 44-60% | 95-98% | headings and labels kept with sentences |
| Whole RAG prompt, AI instruction rewrite, budget 250 | - | 1,292 -> 204 (84% cut), answer kept 97% | |
| Whole RAG prompt, AI rewrite, budget 200 | 1,292 -> 193, 95% | 1,292 -> 179 (86% cut), 92% | |
| GitHub search API JSON (repos) | 36,522 (minified) | 27,935 (-24%) | header + rows for uniform arrays |
| TOON's benchmark repos JSON | 11,703 (minified) | 8,685 (-26%) | same |
| Code (promptslim's own Python / JS) | kept whole | -72% / -55% | outline unless a body matches the question |

Also new: the question stays word for word; a rewrite that would lose a rule falls back to a safer level automatically; repeated messages and superseded tool results leave chat history; log runs keep their first and last line; `--answer short|terse|keywords` adds one line at the end to shorten answers. Output savings need a live model: `bench/live_bench.py` compares original, slim, slim+short and slim+terse on answers and input+output tokens.


## Round 6 (v0.7.0): the 1000 -> 150 goal

Measured offline, no API key. Quality check: SQuAD 2.0 questions, each with its answer paragraph hidden among other paragraphs from the same article (~1,100 tokens). "Answer kept" = the gold answer is still in the compressed text. Tuning used questions 100-300; the numbers below are on the held-out questions 0-100.

**Documents only** (`compress_context` / `context`):

| Budget | Tokens | Cut | Answer kept | First-N cut, same budget | Random sentences |
|---|---|---|---|---|---|
| 100 | 1,097 -> ~93 | 92% | 91% | - | - |
| 150 | 1,097 -> ~141 | 87% | 96% | 18% | 27% |
| 250 | 1,097 -> ~240 | 78% | 99% | - | - |

**Whole RAG prompt** (instructions + documents + question, `slim`):

| Budget | Instructions | Tokens | Cut | Answer kept | Rules kept (check) |
|---|---|---|---|---|---|
| 150 | rules only (max level) | 1,292 -> 240 | 81% | 85% | pass |
| 200 | rules only | 1,292 -> 264 | 80% | 91% | pass |
| 200 | AI telegraphic rewrite | 1,292 -> 193 | 85% | 95% | pass |
| 300 | AI telegraphic rewrite | 1,292 -> 290 | 78% | 97% | pass |

**Instructions only** (o200k tokens, the 5 examples, 1,042 total): safe 931 (-11%), aggressive 896 (-14%), new max level 827 (-21%), AI rewrite in max style (`examples/rewrites_max/`) 502 (-52%), all passing the preservation check. On 1,500 public prompts the max level had 0 check failures.

What this means: 1,000 -> 150 is reachable when most of a prompt is documents, history or tool output. Instructions alone stop near half: cutting rules harder loses rules (a 2026 controlled trial, arXiv 2603.23525, found 80% truncation raised total cost through longer answers). Answer quality with a live model is not measured yet: run `bench/live_bench.py` with your key.


Five realistic, hand-written prompts in `examples/`. Token counts below are **real counts with OpenAI's o200k_base tokenizer** (via gpt-tokenizer). Claude, Gemini and Llama tokenizers give different absolute numbers; the percentages are what to compare.

| Prompt | Original | Safe rules | Aggressive rules | Model rewrite (basic mode) |
|---|---|---|---|---|
| Support agent | 257 | 208 (-19%) | 208 (-19%) | 128 (-50%) |
| Email classifier | 181 | 169 (-7%) | 169 (-7%) | 116 (-36%) |
| Invoice extractor | 192 | 173 (-10%) | 138 (-28%) | 109 (-43%) |
| RAG answer | 181 | 169 (-7%) | 169 (-7%) | 103 (-43%) |
| Coding agent | 231 | 214 (-7%) | 214 (-7%) | 135 (-42%) |
| **Total** | **1,042** | **933 (-10%)** | **898 (-14%)** | **591 (-43%)** |

- Every rewrite passes the preservation check: all placeholders, numbers, URLs, quoted strings, code/JSON and tags kept. Remaining warnings name words a person should confirm (for example "polite" in the support prompt, now kept).
- "Model rewrite" is the skill's basic mode: rules first, then the AI compresses under the skill's rules. These were written by Claude following SKILL.md (`examples/rewrites/`). They have **not** been A/B tested on a live model; that needs a model API key.
- These are input savings only. Advanced-mode changes to output (length limits, no visible step-by-step reasoning) usually save more, but only a live A/B run can measure them.

## What advanced mode flags

| Prompt | Top findings |
|---|---|
| Support agent | no output length; visible step-by-step reasoning; date and variables early (cache); 40-word role paragraph |
| RAG answer | visible reasoning; question before documents; date early (cache); long role line |
| Coding agent | no output length and "explain every change in detail"; tool list repeated in the prompt (~66 tokens); restated rules; ALL-CAPS emphasis |
| Classifier | 6 examples (2-3 may do; A/B test first); simple task, so a smaller model may do |
| Extractor | simple extraction task, so a smaller model may do; JSON example can be minified |

## Token estimate accuracy

The built-in estimate (used when no provider tokenizer is reachable) was tuned against o200k_base on 22 files of prose, prompts, Markdown, code and JSON: mean error 3.4% (it was 34% in round 1). Each example stays within 10% (tested).

## Stress test on 1,500 public prompts (round 3)

The rules ran on 1,500 prompts from the public awesome-chatgpt-prompts collection (716k tokens, estimate).
- Preservation check failures: **0**.
- Savings: safe 0.4%, aggressive 1.4% (after round 4's new rules). Most of these prompts are already short persona prompts, so the rules alone find little; the bigger cuts come from the model rewrite and advanced-mode changes.
- Reading the diffs found 6 bugs, now fixed and tested: Python `__name__` lost its underscores, `a ** b` and `(??)` were treated as Markdown or emphasis, a space was removed in `- ?`, wrapped lines got capitalized, repeated code lines and YAML frontmatter were edited. Code-like and `key: value` lines are now never deduplicated, and frontmatter is never touched.

## Round 4

- 13 new rules mined from how often wordy openers appear in the 1,500 prompts ("Your goal is to", "You should", "Be sure to", "ensure that", "in the form of" and others). "You should not / never" is left alone. Rule edits on the corpus went from 375 to 441 filler fixes with 0 check failures.

## Round 5: project scan

`promptslim scan .` (also in the skill's script and as the MCP tool `scan_project`) finds the prompts in a project and ranks them by size:
- instruction files tools load every session (CLAUDE.md, AGENTS.md, GEMINI.md, .cursorrules, copilot-instructions.md, agent and rule files),
- prompt and template files (`prompts/`, `templates/`, `.prompt`, `.j2` and similar),
- prompt strings in Python, JavaScript and TypeScript code (system prompts, `content`, `instructions`, f-strings and template literals).

It skips docstrings, comments, SQL, HTML, READMEs, installed skills and dependency folders. On the sample project in `examples/sample_project` it finds all 5 prompts and nothing else. False hits on large real codebases (the installed anthropic, openai, mcp, pip and npm packages, thousands of files): 0, 1, 0, 0 and 3, each under 120 tokens.
