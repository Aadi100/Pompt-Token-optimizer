# promptslim: prompt optimizer skill + agent for your projects

Cut the tokens your prompts use while keeping the results the same. Install it into any project with one command; it works with any AI tool that reads Agent Skills and with any model provider.

## What gets installed into your project

| Piece | Where in the project | What it does |
|---|---|---|
| **Skill** `prompt-optimizer` | `.claude/skills/`, `.agents/skills/` (more with `--tools`) | Basic mode: rewrite one prompt with before/after tokens. Advanced mode: audit a whole setup and A/B test the result. Includes a no-dependency script. |
| **Agent** `prompt-optimizer` | `.claude/agents/`, `.github/agents/` | Scans the project for prompts (CLAUDE.md/AGENTS.md, prompt files, prompt strings in Python/JS/TS), ranks them by size, rewrites them, checks nothing was lost, and shows diffs before changing files. |
| **Agent tools** (`promptslim` CLI + MCP server) | `.promptslim/venv/` (git-ignored), `.mcp.json`, `.vscode/mcp.json` | Project scan, token counts, analysis report, preservation check, A/B quality guard with any model, as commands or MCP tools. |

## Install

Unzip `promptslim-project-kit.zip`, then from your project folder:

```bash
# macOS / Linux / WSL
/path/to/promptslim-kit/install.sh .
# Windows PowerShell
\path\to\promptslim-kit\install.ps1 .
```
Options: `--no-cli` (skill and agent only, nothing downloaded), `--no-mcp`, `--tools all` (skill folders for every tool), `--js` (add the JS package to package.json). Needs Python 3.9+. Commit `.claude/`, `.agents/` and `.github/` so your team gets the skill and agent.

Then start a new session in your AI tool and ask: "optimize the prompts in this project" or "audit this system prompt, advanced mode".

## Biggest cuts: `slim`

```bash
promptslim slim prompt.txt --budget 250 --out slim.txt     # whole prompt; budget is a ceiling
promptslim slim prompt.txt --budget 250 --answer terse     # also shorten the answers (output tokens)
promptslim context doc.txt --query "the question" --budget 150
promptslim tool-output response.json                        # JSON and logs
promptslim outline src/app.py --query "login bug"           # code as an outline
```
`slim` rewrites instructions tersely (checked rule by rule, with automatic fallback), keeps the question word for word, keeps only the document sentences the question needs together with their headings and `[doc N]` labels, the last chat turns without repeats, the important log lines, JSON arrays as compact tables, code as outlines, and 3 varied examples. Measured on held-out SQuAD questions: documents 1,093 -> 133 tokens with the answer kept 98%; a 1,292-token RAG prompt -> 204 tokens with the answer kept 97% (`RESULTS.md`). In code: `compress_context(doc, question, budget)` in Python or `compressContext(doc, {query, budget})` in JS.

## How "no quality loss" is handled

Checked, not promised:
1. **Preservation check** (offline, always): placeholders, numbers, URLs, emails, quoted strings, code/JSON and tags must survive; rules with must/never/only are matched and negations tracked.
2. **A/B guard** (needs a model key): runs the original and optimized prompt on your test inputs; deterministic checks can't regress, a judge model compares answers in both orders, and total tokens (input + output) must go down.

Models are `provider:model`: `anthropic:`, `openai:`, `gemini:`, `mistral:`, `groq:`, `openrouter:`, `deepseek:`, `together:`, `ollama:` (local), `compat:` (any OpenAI-compatible server), `litellm:`, `mock`. Token counts use the provider's tokenizer when reachable; otherwise a built-in estimate tuned to OpenAI's o200k tokenizer (about 3% mean error).

Live check with your own key: `python bench/live_bench.py --model deepseek:deepseek-chat --n 30` compares answers and input+output tokens for original, slim, slim+short and slim+terse.

See `SETUP.md` (per-tool details), `RESULTS.md` (measured savings), `RESEARCH.md` (sources), `CREDITS.md` (projects that shaped the methods), `RESEARCH_TOOLS.md` (31 optimizers compared).
