"""Command line: promptslim <command> ...  (run `promptslim -h`)."""
from __future__ import annotations

import argparse
import json
import sys

from . import core


def _read(path: str) -> str:
    return sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()


def _write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="promptslim", description="Cut prompt tokens without losing quality.")
    p.add_argument("--version", action="version", version=core.__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("count", help="count tokens (exact with --model when a tokenizer is reachable)")
    c.add_argument("file")
    c.add_argument("--model", help="e.g. anthropic:claude-opus-5-5, openai:gpt-..., hf:<id>; default: estimate")

    o = sub.add_parser("optimize", help="rewrite a prompt (rules; add --llm for a model rewrite)")
    o.add_argument("file")
    o.add_argument("--level", choices=["safe", "aggressive", "max"], default="safe")
    o.add_argument("--llm", metavar="MODEL", help="also run a model rewrite with this model")
    o.add_argument("--out")
    o.add_argument("--diff", action="store_true")
    o.add_argument("--json", action="store_true")

    k = sub.add_parser("check", help="offline preservation check between two prompts")
    k.add_argument("original")
    k.add_argument("optimized")

    for name, hlp in (("slim", "shrink a whole prompt toward a token budget"),
                      ("context", "keep only the sentences of a document that a question needs"),
                      ("tool-output", "shrink JSON, logs or command output before it goes into a prompt"),
                      ("outline", "code as signatures and docstrings; bodies kept only where they match --query")):
        x = sub.add_parser(name, help=hlp, add_help=False)
        x.add_argument("rest", nargs=argparse.REMAINDER)

    sc = sub.add_parser("scan", help="find the prompts in a project and rank them by size")
    sc.add_argument("folder", nargs="?", default=".")
    sc.add_argument("--json", action="store_true")
    sc.add_argument("--top", type=int, default=30)

    a = sub.add_parser("analyze", help="advanced: find token waste and cost levers, write a report")
    a.add_argument("file")
    a.add_argument("--provider", default="other", choices=sorted(core.CACHE_FACTS))
    a.add_argument("--report")
    a.add_argument("--calls-per-day", type=int, default=0)
    a.add_argument("--price-in", type=float, default=0.0)
    a.add_argument("--price-out", type=float, default=0.0)
    a.add_argument("--json", action="store_true")

    g = sub.add_parser("guard", help="A/B test original vs optimized on test cases")
    g.add_argument("original")
    g.add_argument("optimized")
    g.add_argument("--cases", required=True, help="JSONL test cases")
    g.add_argument("--model", help="model that runs the prompts (provider:model)")
    g.add_argument("--judge", help="judge model (default: same as --model)")
    g.add_argument("--tolerance", type=float, default=0.05)
    g.add_argument("--samples", type=int, default=1)
    g.add_argument("--details", action="store_true")

    u = sub.add_parser("auto", help="advanced: try LLM + rule rewrites, keep the smallest that passes the guard")
    u.add_argument("file")
    u.add_argument("--cases", help="JSONL test cases (without them only the offline check runs)")
    u.add_argument("--model")
    u.add_argument("--judge")
    u.add_argument("--rewrite-model")
    u.add_argument("--no-llm", action="store_true")
    u.add_argument("--tolerance", type=float, default=0.05)
    u.add_argument("--out")

    s = sub.add_parser("serve", help="run the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8787)

    sub.add_parser("mcp", help="run the MCP server over stdio")

    args = p.parse_args(argv)

    if args.cmd in ("slim", "context", "tool-output", "outline"):
        return core.main([args.cmd] + args.rest)

    if args.cmd == "scan":
        return core.main(["scan", args.folder, "--top", str(args.top)] + (["--json"] if args.json else []))

    if args.cmd in ("check", "analyze"):
        rest = [args.cmd] + ([args.original, args.optimized] if args.cmd == "check" else [args.file])
        if args.cmd == "analyze":
            rest += ["--provider", args.provider, "--calls-per-day", str(args.calls_per_day),
                     "--price-in", str(args.price_in), "--price-out", str(args.price_out)]
            if args.report:
                rest += ["--report", args.report]
            if args.json:
                rest.append("--json")
        return core.main(rest)

    if args.cmd == "count":
        from .providers import count_tokens

        n, exact = count_tokens(_read(args.file), args.model)
        print(f"{n} tokens ({'exact' if exact else 'estimate'})")
        return 0

    if args.cmd == "optimize":
        text = _read(args.file)
        res = core.optimize(text, args.level)
        out = res.optimized
        if args.llm:
            from .guard import llm_rewrite
            from .providers import get_provider

            out = llm_rewrite(out, get_provider(args.llm))
            res.optimized = out
            res.tokens_after = core.estimate_tokens(out)
            res.check = core.check_preservation(text, out).to_dict()
            res.applied["llm"] = 1
        if args.out:
            _write(args.out, out)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        else:
            if not args.out:
                print(out)
            if args.diff:
                print(core.unified_diff(text, out), file=sys.stderr)
            print(f"tokens (est.): {res.tokens_before} -> {res.tokens_after} (-{res.saved}, {res.saved_pct:.1f}%)", file=sys.stderr)
            print(f"preservation check: {'PASS' if res.check['passed'] else 'FAIL'} {res.check['missing'] or ''}", file=sys.stderr)
            for w in res.check["warnings"]:
                print(f"  warning: {w}", file=sys.stderr)
        return 0 if res.check["passed"] else 2

    if args.cmd == "guard":
        from .guard import ab_test, load_cases

        rep = ab_test(_read(args.original), _read(args.optimized), load_cases(args.cases),
                      args.model, args.judge, args.tolerance, args.samples)
        print(json.dumps(rep.to_dict(details=args.details), indent=2, ensure_ascii=False))
        return 0 if rep.accepted else 3

    if args.cmd == "auto":
        from .guard import auto_optimize, load_cases

        cases = load_cases(args.cases) if args.cases else None
        r = auto_optimize(_read(args.file), cases, args.model, args.judge, args.rewrite_model,
                          args.tolerance, use_llm=not args.no_llm)
        if args.out:
            _write(args.out, r.prompt)
        summary = {"chosen": r.chosen, "candidates": [{k: v for k, v in c.items() if k != "text"} for c in r.candidates],
                   "guard": r.report}
        print(json.dumps(summary, indent=2, ensure_ascii=False), file=sys.stderr)
        if not args.out:
            print(r.prompt)
        return 0

    if args.cmd == "serve":
        from .server import serve

        serve(args.host, args.port)
        return 0

    if args.cmd == "mcp":
        from .mcp_server import run

        run()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
