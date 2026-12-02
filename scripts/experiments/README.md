# `scripts/experiments/` — measurements that already answered their question

Moved here in the P13 scripts triage (`docs/internal/quality/P13_scripts.md` §H). Nothing in
this directory is imported by the bot, run by compose, or referenced by a test. Each one is a
**record of a measurement** whose result is written up somewhere else: the file is kept because
the number behind a setting or a doc claim came out of it, and re-running it is how you check
that claim — not because it is a tool you reach for.

They are out of the coverage surface (`pyproject.toml` `[tool.coverage.run] omit` names
`scripts/experiments/*`): they read gitignored `data/`, talk to live sidecars, and several
assume the index/backend state of the week they were written.

The inventory is enforced: `tests/test_repo_hygiene.py` fails if a file lands here without
appearing below, and fails if a name below no longer exists. Add a row when you move something
in, and say what superseded it.

## What is here, and what it settled

| script | the question it asked | what it answered | where the result lives | superseded by |
|---|---|---|---|---|
| `rag_probe.py` | do German and English game queries reach the right chunk through the real pipeline? | wrote `data/rag_probe_results.json`; 33-query golden set assembled | `docs/internal/RAG_ANALYSIS_2026-09-27.md` §1 (protocol table) | `scripts/rag_eval.py`, which embedded this golden set and calls itself "the standing tool" |
| `rag_probe_after.py` | same 33 queries after the 2026-09-27 fixes | `data/rag_probe_results_after.json`, the before/after pair | `docs/internal/RAG_ANALYSIS_2026-09-27.md` (before/after columns) | `scripts/rag_eval.py` |
| `rag_probe_after2.py` | the same 33 queries through `retrieve_kb_documents()` **including** the German→rewrite path | the hit-rate baseline the reranker work was measured against | `docs/internal/RAG_ANALYSIS_2026-09-27.md`; the query list itself | `scripts/rag_eval.py` (the list was copied into it verbatim) |
| `rag_probe2_embed_compare.py` | are the quantized GGUF index vectors degrading retrieval? | **No** — full-precision local bge-m3 and the GGUF index scored identically (0.568 vs 0.569), so the `INDEX_EMBED_MODEL differs` startup warning was a false alarm | `docs/internal/RAG_ANALYSIS_2026-09-27.md` item 4, and its "non-issues ruled out" list | nothing to fix; the finding is why `EMBED_BACKEND` stayed a knob rather than a migration |
| `rag_probe3_table_test.py` | does converting an HTML `<table>` to plain text improve retrieval? | Yes — plain-text table rows beat the raw chunk | `docs/internal/RAG_ANALYSIS_2026-09-27.md`; implemented as `_table_to_plain_text` in `kb/chunker.py` (§"HTML table → plain text") | the production converter in `kb/chunker.py` — the prototype's job is done |
| `rag_probe4_variants.py` | which chunk shape + query expansion wins for German query → English KB? | per-row chunks with section context, plus an expanded English query | `docs/internal/RAG_ANALYSIS_2026-09-27.md`; the "simulated rewriter" arm became real | `kb/query_rewriter.py` behind `RAG_QUERY_REWRITER` (default on) — the arm it simulated is production |
| `rag_probe5_gemma_compare.py` | BAAI/bge-m3 vs EmbeddingGemma 2 on this corpus | full comparison table, per-query scores, the decision to stay on bge-m3 | `docs/internal/EVAL_EMBEDDINGGEMMA.md` (the report **is** this script's output) | the report; re-run only if a model swap is actually on the table |

## How they run

None of them are run from the repo root the way the standing tools are — they were written to
execute **inside the bot container**, mostly against a live index and live sidecars, and most of
them are piped through stdin:

```bash
docker compose exec -T bot python /app/scripts/experiments/rag_probe.py
docker compose exec -T bot python - < scripts/experiments/rag_probe3_table_test.py
```

`/app/scripts` is the image's `COPY . .`, **not a mount** — after editing one of these on the
host you must `docker cp` it in (or rebuild) or the re-run executes the version the image was
built with. Same warning as `docs/internal/quality/P13_scripts.md` §E.

Several write into `/app/data/` (bind-mounted to the host `data/`), so read-only claims in
their docstrings matter: `rag_probe.py` and `rag_probe_after.py` deliberately write a JSON
report, the rest do not write.

## What stayed in `scripts/`, and why the line is drawn there

`rag_eval.py`, `rag_benchmark.py`, `rag_answer_eval.py`, `rag_agent_probe.py`,
`rag_floor_probe.py`, `rag_mode_compare.py` are **standing harnesses**: something in the shipped
configuration or in a doc tells you to re-run them. `docs/configuration.md` is the clearest —
"do not shrink `RERANK_TOP_K` / `RERANK_MAX_CHARS` or the server's `-c` context without
re-running `scripts/rag_floor_probe.py`" — and that sentence is why `rag_floor_probe.py` is a
tool and not an experiment. The test for the difference is a question you can answer from the
tree: *is there a live instruction elsewhere that sends a reader to this file?* The seven moved
here have no such instruction; they have a dated write-up.
