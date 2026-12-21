# Research notes (what the techniques rest on)

Measured = a published experiment reported it. Results vary by model and task; the A/B guard exists to check them on your inputs.

1. **Prompt caching with a stable prefix.** Biggest lever for repeated prompts. Anthropic: cache reads 0.1x input price (0.05x on Claude Opus 5.5 and Sonnet 5.5), writes 1.25x (5 min) or 2x (1 h), 512-token minimum on current models, prefix order tools -> system -> messages. OpenAI: automatic on supported models, 1,024-token minimum, cached input up to 90-95% cheaper, "put static content first". Gemini 2.5: implicit caching, 75% discount, 1,024/2,048-token minimums. Source: each provider's caching docs.
2. **Output tokens dominate cost.** Output is priced several times input (Claude Opus 5.5: $4 in, $20 out per 1M). State length and format; don't use max_tokens to shorten (it truncates).
3. **Short reasoning.** Chain of Draft (arXiv 2502.18600), measured: as little as 7.6% of chain-of-thought tokens, matching or beating CoT accuracy on its benchmarks (best case).
4. **Learned compression.** LLMLingua (arXiv 2310.05736), measured: up to 20x with ~1.5-point loss on GSM8K, but 8.5-13 point loss on BBH at 5-7x. LLMLingua-2 (arXiv 2403.12968): 2-5x, 1.6-2.9x faster end to end. Good for long retrieved context, risky for instructions; on the roadmap as an optional plug-in.
5. **Less input can mean better answers.** Same Task, More Tokens (ACL 2024), measured: reasoning degrades as input grows, far below the context limit.
6. **Placement.** Lost in the Middle (TACL 2024), measured: best when key information is at the start or end.
7. **JSON and reasoning order.** Let Me Speak Freely? (arXiv 2408.02442), measured: strict JSON mode cut GPT-3.5 GSM8K accuracy from ~77% to ~49%, largely because the answer came before the reasoning; JSON helped classification.
8. **Routing.** RouteLLM (arXiv 2406.18665), measured: over 2x cost cuts in some settings by sending easy queries to a weaker model.
9. **Judge position bias.** LLM judges favor one answer slot; the guard judges both orders and counts disagreements as ties.
10. **Agent Skills format.** agentskills.io spec: `name` (64 chars, lowercase-hyphen, matches folder), `description` (1,024 chars), body under ~5,000 tokens / 500 lines, optional scripts/, references/, assets/. Anthropic's Oct 2026 post says 70+ platforms adopted it.

Links: https://arxiv.org/abs/2502.18600 · https://arxiv.org/abs/2310.05736 · https://arxiv.org/abs/2403.12968 · https://aclanthology.org/2024.acl-long.818 · https://arxiv.org/abs/2307.03172 · https://arxiv.org/abs/2408.02442 · https://arxiv.org/abs/2406.18665 · https://platform.claude.com/docs/en/build-with-claude/prompt-caching · https://developers.openai.com/api/docs/guides/prompt-caching · https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/ · https://agentskills.io/specification · https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation
