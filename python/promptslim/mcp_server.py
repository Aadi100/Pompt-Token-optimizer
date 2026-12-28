"""MCP server (stdio). Works with the official `mcp` Python SDK v1 or v2.

Add to any MCP client, e.g.:
  {"command": "promptslim", "args": ["mcp"]}
"""
from __future__ import annotations

from . import core


def _server_cls():
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x

        return FastMCP


def build():
    srv = _server_cls()(
        "promptslim",
        instructions="Cut prompt tokens without losing quality. Use optimize_prompt for a quick rewrite, "
        "analyze_prompt for a full cost report, check_preservation to verify a rewrite, and ab_test "
        "to compare two prompts on test inputs with a real model.",
    )

    @srv.tool()
    def count_tokens(text: str, model: str = "") -> dict:
        """Count tokens. Pass model as provider:model for an exact count when that tokenizer is reachable; otherwise an estimate."""
        from .providers import count_tokens as ct

        n, exact = ct(text, model or None)
        return {"tokens": n, "exact": exact}

    @srv.tool()
    def optimize_prompt(text: str, level: str = "safe", llm_model: str = "") -> dict:
        """Rewrite a prompt to use fewer tokens. level: safe or aggressive. llm_model (provider:model) adds a model rewrite. Returns the new prompt, token counts and a preservation check."""
        res = core.optimize(text, level)
        if llm_model:
            from .guard import llm_rewrite
            from .providers import get_provider

            res.optimized = llm_rewrite(res.optimized, get_provider(llm_model))
            res.tokens_after = core.estimate_tokens(res.optimized)
            res.check = core.check_preservation(text, res.optimized).to_dict()
        return res.to_dict()

    @srv.tool()
    def slim_prompt(text: str, budget: int = 0, query: str = "", level: str = "max", keep_examples: int = 3) -> dict:
        """Shrink a whole prompt toward a token budget: instructions get a telegraphic rewrite, <documents>/<context> keep only the sentences the question needs, <history> keeps recent turns, <tool_output>/<logs> are filtered, few-shot examples cut to keep_examples. Returns the prompt, token counts per part and the instruction preservation check."""
        r = core.slim(text, query, budget or None, level, keep_examples)
        return r.to_dict()

    @srv.tool()
    def compress_context(text: str, query: str = "", budget: int = 0, ratio: float = 0.0) -> dict:
        """Keep only the sentences of a document, search results or notes that the question needs (or the most informative ones without a question), up to budget tokens or ratio of the original."""
        return core.compress_context(text, query, budget or None, ratio or None).to_dict()

    @srv.tool()
    def scan_project(folder: str = ".", top: int = 30) -> dict:
        """Find the prompts in a project (instruction files like CLAUDE.md/AGENTS.md, prompt and template files, prompt strings in Python/JS/TS code) and rank them by size, with the safe saving and main levers for each."""
        from dataclasses import asdict

        found = core.scan_project(folder)
        return {"count": len(found), "total_tokens": sum(f.tokens for f in found),
                "prompts": [asdict(f) for f in found[:top]], "table_markdown": core.render_scan(found, top)}

    @srv.tool()
    def check_preservation(original: str, optimized: str) -> dict:
        """Check that an optimized prompt kept every placeholder, number, URL, quoted string, code block, tag and hard rule of the original."""
        return core.check_preservation(original, optimized).to_dict()

    @srv.tool()
    def analyze_prompt(text: str, provider: str = "other", calls_per_day: int = 0,
                       price_in: float = 0.0, price_out: float = 0.0) -> dict:
        """Advanced analysis: caching layout, output length, reasoning verbosity, few-shot count, routing and more. Returns findings and a markdown report. Prices are $ per 1M tokens."""
        r = core.analyze(text, provider=provider)
        r["report_markdown"] = core.render_report(r, calls_per_day, price_in, price_out)
        return r

    @srv.tool()
    def ab_test(original: str, optimized: str, cases: list, model: str, judge: str = "",
                tolerance: float = 0.05) -> dict:
        """Run both prompts on test cases with a real model and accept the optimized one only if quality holds. cases: [{"input": "...", "vars": {}, "checks": {"contains": [...]}}]. Spends tokens on your model account."""
        from .guard import Case, ab_test as run

        cs = [Case(c.get("input", ""), c.get("vars", {}), c.get("checks", {}), str(i)) for i, c in enumerate(cases)]
        return run(original, optimized, cs, model, judge or None, tolerance).to_dict(details=False)

    return srv


def run() -> None:
    build().run()


if __name__ == "__main__":
    run()
