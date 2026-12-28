"""promptslim: cut prompt tokens without losing output quality."""
from .core import (
    __version__,
    analyze,
    check_preservation,
    estimate_tokens,
    optimize,
    render_report,
    slim,
    compress_context,
    compress_history,
    slim_tool_output,
    code_outline,
    compact_json,
)

__all__ = ["__version__", "analyze", "check_preservation", "estimate_tokens", "optimize", "render_report", "slim", "compress_context", "compress_history", "slim_tool_output", "code_outline", "compact_json"]


def __getattr__(name):  # lazy: guard/providers pull optional SDKs
    if name in ("ab_test", "auto_optimize", "llm_rewrite", "load_cases", "Case"):
        from . import guard

        return getattr(guard, name)
    if name in ("get_provider", "count_tokens"):
        from . import providers

        return getattr(providers, name)
    raise AttributeError(name)
