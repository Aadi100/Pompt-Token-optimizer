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
    def slim_prompt(text: str, budget: int = 0, query: str = "", level: str = "max", keep_examples: int = 3,
                    answer: str = "", fill: bool = False) -> dict:
        """Shrink a whole prompt toward a token budget (a ceiling: it stops early once the question is covered unless fill=true). Instructions get a telegraphic rewrite checked rule by rule (falls back to a safer level if a rule would be lost), the question stays word for word, <documents>/<context> keep only the sentences the question needs with their headings and doc labels, <history> keeps recent turns and drops repeats, <tool_output>/<logs> are filtered, <code>/<file> become outlines when over budget, few-shot examples cut to keep_examples. answer="short"|"terse"|"keywords" adds one line at the end that shortens answers. Returns the prompt, tokens per part and the preservation check."""
        r = core.slim(text, query, budget or None, level, keep_examples, auto=0.0 if fill else 0.4, answer=answer)
        return r.to_dict()

    @srv.tool()
    def compress_context(text: str, query: str = "", budget: int = 0, ratio: float = 0.0, fill: bool = False) -> dict:
        """Keep only the sentences of a document, search results or notes that the question needs (or the most informative ones without a question), up to budget tokens or ratio of the original. Headings and doc labels like [doc 2] stay with their sentences."""
        return core.compress_context(text, query, budget or None, ratio or None, auto=0.0 if fill else 0.4).to_dict()

    @srv.tool()
    def slim_tool_output(text: str, max_items: int = 20, max_lines: int = 60, format: str = "auto") -> dict:
        """Shrink JSON, logs or command output before it goes into a prompt: drop empty JSON fields, cap long arrays, write uniform arrays as a header plus rows when smaller (format="json" keeps minified JSON), fold runs of similar log lines keeping the first and last, keep errors."""
        out = core.slim_tool_output(text, max_items, max_lines, fmt=format)
        return {"text": out, "tokens_before": core.estimate_tokens(text), "tokens_after": core.estimate_tokens(out)}

    @srv.tool()
    def outline_code(code: str, query: str = "") -> dict:
        """Code as an outline: imports, classes, signatures and docstring first lines; function bodies become "..." unless they mention a query term."""
        out = core.code_outline(code, query)
        return {"text": out, "tokens_before": core.estimate_tokens(code), "tokens_after": core.estimate_tokens(out)}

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
