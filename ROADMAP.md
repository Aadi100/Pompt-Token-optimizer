# Roadmap

Scope: a skill and an agent you install into a project (plus the agent's CLI and MCP server). Editor and browser extensions were dropped.

Needs a model API key or real usage:
- Run the A/B guard on real prompts and test cases to measure output-side savings (length limits, shorter reasoning).
- Calibrate token counts for Claude, Gemini and Llama tokenizers (OpenAI o200k is done: ~3% error).
- Usage-log mode: read request logs to find the most expensive prompts and measure savings after a change.

Needs your Windows machine: run `install.ps1` once (this build environment has no PowerShell; `py install.py .` is the fallback).

Could be added without a key:
- Scan more languages (Go, Java, C#, Ruby) and prompt files inside YAML/JSON configs.
- Batch A/B runs through provider batch APIs (about half price).
- Optional LLMLingua plug-in for long retrieved context.
