# Setup

## 1. Install into a project (recommended)

```bash
./install.sh /path/to/project            # macOS, Linux, WSL, Git Bash
.\install.ps1 C:\path\to\project         # Windows PowerShell (or: py install.py C:\path\to\project)
python install.py /path/to/project       # anywhere with Python 3.9+
```

| Option | Effect |
|---|---|
| (none) | skill in `.claude/skills` and `.agents/skills`; agent in `.claude/agents` and `.github/agents`; CLI + MCP server in `.promptslim/venv`; MCP entry in `.mcp.json` and `.vscode/mcp.json` |
| `--no-cli` | skill and agent only; nothing is downloaded |
| `--no-mcp` | CLI without the MCP server and config |
| `--tools all` or `--tools claude,cursor,...` | which skill folders to write |
| `--js` | `npm install --save-dev` the JS package |
| `--no-agent` | skill only |

Running it again updates the files in place. JSON configs are merged, never replaced; `.promptslim/` is added to `.gitignore`.

### Which tools pick it up

| Tool | Skill folder in the project | Agent file |
|---|---|---|
| Claude Code | `.claude/skills/` | `.claude/agents/prompt-optimizer.md` |
| GitHub Copilot (VS Code, CLI) | `.agents/skills/`, `.claude/skills/` (or `.github/skills/` with `--tools copilot`) | `.github/agents/prompt-optimizer.agent.md` (VS Code also reads `.claude/agents/`) |
| OpenAI Codex | `.agents/skills/` | uses the skill |
| Cursor | `.agents/skills/` (or `.cursor/skills/`) | uses the skill |
| Gemini CLI | `.agents/skills/` (or `.gemini/skills/`) | uses the skill |
| OpenCode | `.agents/skills/`, `.claude/skills/` | uses the skill |
| Windsurf, Kiro | `--tools windsurf,kiro` | uses the skill |

Folder names come from tool docs and guides as of late 2026; tools without an agent-file format use the skill, which carries the same method.

### MCP server
The installer registers `promptslim mcp` in `.mcp.json` (Claude Code; Cursor can import it) and `.vscode/mcp.json` (VS Code, Copilot). Tools: `scan_project`, `slim_prompt`, `compress_context`, `optimize_prompt`, `analyze_prompt`, `check_preservation`, `count_tokens`, `ab_test`. Your tool may ask you to approve the server the first time.

### Model keys (only for the A/B guard and model rewrites)
Set the usual variable for your provider: `ANTHROPIC_API_KEY` (or `ant auth login`), `OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `TOGETHER_API_KEY`; `ollama:<model>` needs Ollama running; any OpenAI-compatible server: `PROMPTSLIM_BASE_URL` + `compat:<model>`.

## 2. Use the CLI
```bash
.promptslim/venv/bin/promptslim scan .                      # every prompt in the project, largest first
.promptslim/venv/bin/promptslim optimize prompts/system.txt --level aggressive --diff
.promptslim/venv/bin/promptslim slim prompts/rag.txt --budget 150 --out prompts/rag.slim.txt   # biggest cut, to a budget
.promptslim/venv/bin/promptslim analyze prompts/system.txt --provider openai --calls-per-day 20000 --price-in 2 --price-out 8 --report report.md
.promptslim/venv/bin/promptslim guard prompts/system.txt prompts/system.opt.txt --cases cases.jsonl --model anthropic:claude-opus-5-5
```
(Windows: `.promptslim\venv\Scripts\promptslim.exe`.) Test cases are JSONL, one per line:
```json
{"vars": {"email": "I was charged twice"}, "checks": {"equals": "billing"}}
{"input": "Summarize: ...", "checks": {"max_words": 60, "not_contains": ["As an AI"]}}
```
Checks: `contains`, `not_contains`, `regex`, `not_regex`, `equals`, `one_of`, `json`, `json_keys`, `max_words`, `min_words`, `max_chars`.

## 3. Use it in code
- Python: `from promptslim import optimize, analyze, check_preservation, slim, compress_context, compress_history, slim_tool_output` and `from promptslim.guard import ab_test`.
- JavaScript/TypeScript (`--js`): `import { optimize, analyze, abTest, getProvider, slim, compressContext } from "promptslim"`.

## 4. Claude apps (claude.ai, phone)
Not a project folder: on the web, open Settings, find Skills, and upload `prompt-optimizer-skill.zip`. It then works in every chat, including on your phone.
