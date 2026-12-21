# promptslim (JavaScript / TypeScript)

Same rules as the Python package (a parity test checks identical output). Zero-dependency core; `@anthropic-ai/sdk` and `openai` are optional peers for model calls.

```js
import { optimize, checkPreservation, analyze, abTest, getProvider, PromptslimClient } from "promptslim";

const r = optimize(prompt, { level: "aggressive" }); // { optimized, tokens_before, tokens_after, check }
const report = analyze(prompt, { provider: "openai" });
const rep = await abTest(prompt, r.optimized, cases, { provider: getProvider("gemini:<model>") });
const api = new PromptslimClient("http://127.0.0.1:8787"); // talks to `promptslim serve`
```

CLI: `npx promptslim optimize prompt.txt --level aggressive`. Tests: `npm test`.
