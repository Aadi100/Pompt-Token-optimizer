# Credits

promptslim is original code (MIT). These projects and papers shaped its methods; no code was copied from them.

| Source | What we learned | Licence |
|---|---|---|
| [LLMLingua / LongLLMLingua / LLMLingua-2](https://github.com/microsoft/LLMLingua) (Microsoft) | Compress context hardest; rank documents by relevance to the question first (coarse stage), then trim inside them. promptslim does this with BM25 statistics instead of a language model, so it runs offline with no downloads. | MIT |
| [Selective Context](https://arxiv.org/abs/2310.06201) (Li et al., 2023) | Score text by information content and drop the predictable parts; promptslim's no-question mode scores sentences by rare terms, numbers and names. | paper |
| [caveman](https://github.com/JuliusBrussee/caveman) (Julius Brussee) | Telegraphic style (no articles, fragments, imperatives) for instructions and a terse-output line; protect code and warnings; back up and check structure after compressing memory files. | MIT |
| [rtk](https://github.com/rtk-ai/rtk) | Filter tool and command output before it enters the context: keep failures, fold repeats, never emit more than the original. | Apache-2.0 (engine BUSL-1.1, not used) |
| [token-optimizer](https://github.com/alexgreensh/token-optimizer) | Progressive disclosure and keeping prompt caches intact; we only read its README. | PolyForm Noncommercial (nothing reused) |
| [Prompt compression trial](https://arxiv.org/abs/2603.23525) and [benchmark study](https://arxiv.org/abs/2603.23527) | Blind truncation of instructions raises output length and cost; moderate instruction cuts plus measuring output tokens. | papers |
| [CAVEWOMAN](https://github.com/danielle34/cavewoman) (Adeyemi, Rossi, Dernoncourt, EMNLP 2026) | Keep the question word for word; shorten the output instead; the best level depends on the model. | paper |
| [TOON](https://github.com/toon-format/toon) | Uniform arrays of objects as one field header plus rows. promptslim's table form is its own simpler format. | MIT |
| [Trimwise](https://github.com/tenwritehq/trimwise) | Keep headings with excerpts; a budget is a ceiling; several sources share one limit with labels. | MIT |
| [ECoRAG](https://github.com/ldilab/ECoRAG) (ACL 2025) | Add evidence until the question is answered, then stop. | Apache-2.0 |
| [leanctx](https://github.com/jia-gao/leanctx) | Compress each part by how much loss it can take; check invariants and fall back. | MIT |
| [contextpress](https://github.com/Taha-azizi/contextpress) | Rules only when they save tokens; keep the asked sentence whole; caching warnings for chat history. | Apache-2.0 |
| [prompt-pruning-layer](https://github.com/Emmimal/prompt-pruning-layer), sqz | Drop superseded tool results and repeated output from history. | MIT / not stated |
| llmtrim, Headroom | Fold log runs; code skeletons; put the terse note at the end so caches hit. | not checked (README only) |
| [DevProjex](https://github.com/Avazbek22/DevProjex), [codemap](https://github.com/AZidan/codemap) | Code as signatures with bodies emptied. | Apache-2.0 / MIT |
| [Telegrapher](https://github.com/sibmike/telegrapher), When Less Is More (NeurIPS 2026), Lost in Compression | Abstractive rewrites of documents can swap facts; learned compressors lose more outside English. | MIT code, CC-BY-SA docs / papers |
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., 2018) | Benchmark questions; `bench/data/squad_rag_sample.jsonl` is a 60-item derived sample. | CC BY-SA 4.0 (the sample keeps this licence) |

Full comparison of the 31 projects read for v0.8: `RESEARCH_TOOLS.md`.
