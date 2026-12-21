# promptslim (Python)

Cut prompt tokens without losing quality. Core has no dependencies; model providers are optional extras.

```bash
pip install .            # or ".[all]"
promptslim optimize prompt.txt --level aggressive --diff
promptslim optimize prompt.txt --llm anthropic:claude-opus-5-5 --out prompt.opt.txt
promptslim check prompt.txt prompt.opt.txt
promptslim analyze prompt.txt --provider openai --report report.md
promptslim guard prompt.txt prompt.opt.txt --cases cases.jsonl --model openai:<model> --judge anthropic:claude-opus-5-5
promptslim auto prompt.txt --cases cases.jsonl --model gemini:<model> --out prompt.opt.txt
promptslim serve      # REST API
promptslim mcp        # MCP server (stdio)
```

```python
from promptslim import optimize, analyze, check_preservation
from promptslim.guard import ab_test, auto_optimize, load_cases

r = optimize(text, "aggressive"); print(r.optimized, r.saved_pct, r.check)
rep = ab_test(text, r.optimized, load_cases("cases.jsonl"), model="mistral:<model>")
```

Tests: `pip install pytest && pytest -q tests` (offline, uses the mock model).
