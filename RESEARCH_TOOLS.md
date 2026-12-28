# What 31 open-source optimizers do, and what promptslim takes from them

Read Dec 28, 2026 (READMEs, configs and published benchmark tables; no code copied). Licences are shown where the repo states one; nothing below is reused as code or text. "Measured" means the project or paper published the number; we did not re-run it unless the last column says so.

| Project | Method | Published result | Lesson for promptslim |
|---|---|---|---|
| CAVEWOMAN (EMNLP 2026 paper; 9 models, 1.28M generations) | Grammatical stripping at 5 levels, applied to the question (input) or asked of the answer (output) | Output compression 1.7x cheaper on average (up to 3x); input compression of the question raised cost up to +96% (models answer longer) and lowered accuracy at every level; best level differs per model | Never compress the question itself; put the big lever on output length; test the level per model (live_bench) |
| caveman (MIT) | Terse-output skill, 3 levels | ~50% fewer output tokens; 33% fewer input tokens in 54 Claude Code runs | Optional terse-answer line (kept) |
| paleo (MIT) | Terse output + hard budget + condense old turns | ~54% median output cut on 6 tasks | Same family as caveman |
| LLMLingua / LongLLMLingua / LLMLingua-2 (MIT) | Small-LM token deletion; question-aware coarse-to-fine | 2-20x; +21% RAG at 1/4 tokens | Done in v0.7 with BM25 (no model download) |
| Lost in Compression (Apache-2.0, 10 languages) | Audit of learned compressors vs TF-IDF, truncation | Learned compressors lose more outside English | Keep lexical methods language-neutral; Urdu/Hindi users should A/B |
| When Less Is More (NeurIPS 2026) | Abstractive compressors of several sizes | Bigger compressors overwrite source facts | Extract document sentences; don't let an AI paraphrase documents |
| Telegrapher (MIT code, CC-BY-SA grammar) | LLM rewrites documents into atomic fact lines with symbols | ~50% on LongBench-v2, 99% key facts kept | Optional "compress once" fact-line rewrite for static docs; grammar not copied |
| leanctx (MIT) | Route each segment by loss tolerance (code/JSON verbatim, prose compressed), check invariants, fall back to original | +18.7% extra cut on LongBench v2 | Add automatic fallback when the preservation check fails |
| Trimwise (MIT) | Query-aware excerpts within a hard limit, keeps original order and headings; several sources share one limit with labels | (examples only) | Keep the heading / doc label of every kept sentence |
| contextpress (Apache-2.0) | Deterministic stages: filler, abbreviations that only apply if they save tokens, recency, trim middle of chat, "finish a split asked sentence" | rag_doc medium: 55.7% saved, asked sentence kept; chat high loses 45% of facts | Token-gate rules; chat history needs care |
| Headroom | Content router: JSON crusher, code compressor, prose model; cache aligner; terse note at end of system prompt | 21-57% on agent scenarios; SQuAD v2 97% at 19% compression | Put the terse note at the end so caches still hit |
| llmtrim | Quality-gated proxy, revert any step that doesn't save tokens; log template folding; code skeletons | -31% input, -74% output | Fold repeated log lines with their values; code skeleton mode |
| sqz | Per-command formatters; dedup output the model already saw | 24.7% avg, 92% on repeats; 0% on stack traces | Drop repeated tool output in history |
| prompt-pruning-layer (MIT) | Expire superseded tool state, collapse duplicates, prove no needed fact dropped | 27-34% on RAG/agent threads, 100% facts | Same: supersede older tool results |
| TOON (MIT) | YAML-like nesting + CSV-like tables for uniform arrays of objects | 30-60% fewer tokens than JSON on uniform arrays, same retrieval accuracy | Table form for uniform JSON arrays in tool output and data |
| rtk (Apache-2.0), snip (MIT), ztk (MIT) | Per-command filters for git, test runners, builds | 60-99% on command output | Summarise test-runner and git output |
| Sophon (MIT) | Deterministic MCP compressor; honest per-dimension benches | 84.7% blended on agent traffic | Publish per-part numbers (done) |
| DevProjex (Apache-2.0), codemap (MIT), ripwire | Code as signatures, bodies emptied | ~3x on pure code; 41-83% on code sessions | Code skeleton for code context not related to the question |
| ECoRAG (ACL 2025, Apache-2.0) | Evidence-ranked sentences, add more until the answer is supported | Better RAG at fewer tokens | Adaptive budget: stop when the question is covered |
| Perception Compressor (MIT) | Guiding questions, per-document ratios, key info at edges | Beats LongLLMLingua on NQ/LongBench | Per-document budget by relevance (done via coarse score) |
| less-tokens (MIT) | 11 lexical techniques, 4 presets | Balanced 30% at BERTScore 0.91; max 40% at 0.88 | Lexical-only cuts top out near 30-40% |
| PromptTrim (MIT) | Careful rules + o200k ledger; argues caching first | ~1% on already-careful prompts | Honest: well-written prompts shrink little |
| prompt-compression | Iterative rewrite, stop when held-out quality drops | Pareto frontier search | Budget sweep against the benchmark |
| untoken (MIT), EntropySqueezer, fast-pruner | Learned or entropy token selectors | ~50% on short passages | Needs model weights; skipped |
| claude-lean (MIT) | Turns off hidden Claude Code background requests | ~20% cost on 33 SWE-bench tasks | Out of scope (tool settings, not prompts) |
| awesome-llm-token-optimization | Curated list, audited Oct 2026 | Real multi-lever results land at 40-62% end to end | Keep claims honest; caching and batch are separate levers |
| OpenCE, recursive-llm, token-reducer, ASK token optimizer, promptrim | Context engineering kits, recursive long-context, "90-98%" claims without accuracy data | - | Claims without a quality benchmark are not used |

## Plan for v0.8 (from the table)
1. Keep the question word for word (CAVEWOMAN).
2. Keep each kept sentence's heading or document label, so citations like [doc 2] still work (Trimwise).
3. Adaptive budget: stop adding sentences once the question is covered (ECoRAG).
4. Fallback to a safer level when the instruction check fails (leanctx).
5. TOON-style tables for uniform JSON arrays (TOON), log folding with values (llmtrim), superseded tool results dropped from history (prompt-pruning-layer, sqz).
6. Code skeleton for code context (DevProjex, llmtrim).
7. Output side: terse-answer levels placed at the end of the prompt (CAVEWOMAN, Headroom), measured live with bench/live_bench.py.
