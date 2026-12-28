# Roadmap

Scope: a skill and an agent you install into a project (plus the agent's CLI and MCP server). Editor and browser extensions were dropped.

Needs a model API key or real usage:
- Run `bench/live_bench.py` (original vs slim vs slim+short vs slim+terse) with a real model to confirm answers stay right and to measure output-token savings.
- Run the A/B guard on real prompts and test cases to measure output-side savings (length limits, shorter reasoning).
- Calibrate token counts for Claude, Gemini and Llama tokenizers (OpenAI o200k is done: ~3% error).
- Usage-log mode: read request logs to find the most expensive prompts and measure savings after a change.

Needs your Windows machine: run `install.ps1` once (this build environment has no PowerShell; `py install.py .` is the fallback).

Could be added without a key:
- Scan more languages (Go, Java, C#, Ruby) and prompt files inside YAML/JSON configs.
- Batch A/B runs through provider batch APIs (about half price).
- Optional LLMLingua-2 plug-in for token-level compression inside kept sentences (needs model downloads).
- Multi-hop questions: keep sentences that link two kept facts (`--fill` or a bigger budget works today).
- Per-command summaries for test runners and git (rtk/snip style).
- Optional field filters for API JSON (drop hypermedia `*_url` fields when the user allows).
