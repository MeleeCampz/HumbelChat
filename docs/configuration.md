# Configuration

All environment variables are loaded from `.env` at the project root. Copy `.env.example` to `.env` and edit it before first run.

## Required

| Variable | Description | Default |
|---|---|---|
| `DISCORD_BOT_TOKEN` | Discord bot token | — |
| `INFER_URL` | Base URL for the AI inference backend | `http://127.0.0.1:11434/v1` |
| `INFER_API_KEY` | API key for the inference provider | *(empty for local)* |

## AI provider

| Variable | Description | Default |
|---|---|---|
| `MODEL_NAME` | Default model slug for AI requests. **Measured alternative, DUAL-GPU ONLY (2026-12-06, backlog #91):** Strata's `qwen4-35b-a3b-ud-iq3_xxs-q4lite-131k` on port 8893 decodes at 150–190 tok/s against Qwen3.8-Flash-Next's 108 and prefills a 60K prompt at 4.7–5.5k tok/s against 2.2k, on the same 15/17 quality battery (`C:/Repos/Strata/EXPERIMENTS.md` §27–§28); our own 400-token probe read 65→89 tok/s on the current model and the RAG benchmark baseline is recall@1 7/8 · recall@2 8/8 · 11.1 s median. **That arm ran on BOTH cards** (`"gpu": [1, 0]`, `layer_split 24`, 14.9 + 8.8 GiB VRAM) — the one thing this deployment cannot give it, because GPU 0 paints images and runs the RAG sidecars, and the chat model must never need it. The model is ~34 GB of GGUF against a single 16 GB card, so a single-GPU bring-up is a different quant (IQ2_XS ≈ 12 GB) and its own measurement, not a config tweak. Today's served model is `…-SingleGPU-150k-vision-cpu-c28-clean` (`"gpu": 1`) and that stays | *(empty — uses character config)* |
| `SYSTEM_PROMPT` | Fallback system prompt when a character has none | *(empty)* |
| `FALLBACK_MODELS` | Comma-separated model slugs tried in order if the primary model fails (used by `/summarize` and `/translate`) | *(empty)* |
| `SESSION_RECAP_PROMPT` | System prompt used by `/end_session` to write the AI session recap (a very brief digest: what happened + next steps), delivered at the next `/start_session`; empty = built-in default | *(empty — built-in default)* |
| `SESSION_IMAGES_DIR` | Folder where `/end_session` session-highlight moments are archived (vault convention: one `Images/` folder, files named `Session_NN_moment-<i>_<title-slug>.webp` — the SHORT moment title in the name, never the prompt; embedded in the session `notes.md`); empty = the `Images/` sibling of the session-log dir | *(empty — derived)* |
| `AI_TIMEOUT_S` | Maximum silence from the AI backend before a request fails (seconds) — see *Timeouts* below | `120` |
| `AI_HEALTH_CHECK_INTERVAL` | `0` probes once at startup; positive integer repeats liveness checks every N seconds | `0` |
| `AI_HEALTH_CHECK_TIMEOUT` | Timeout for each liveness probe | `5` |
| `SUMMARY_CALL_MAX_TOKENS` | Token cap for summary calls (`/summarize`, `/end_session` overview); `0` = model maximum output length | `0` |
| `MAX_TOKENS` / `MAX_TOKENS_HARD_CAP` | **Deprecated** — no longer applied as global defaults; kept for reference | `8000` / `16384` |

## Response length

Requests omit `max_tokens` by default, so the backend (LM Studio) lets the
model use its **maximum output length**. A per-character `max_tokens` in
`characters.json` is still honoured when explicitly set. Summary calls can be
capped separately with `SUMMARY_CALL_MAX_TOKENS`. If a response is truncated
(`finish_reason` `length`) with an empty answer, the bot reports a friendly
error (the model's own output limit was exhausted); a partial answer is
delivered as-is. Long outputs are split into multiple Discord messages.

## Timeouts

A single knob governs all AI calls: **`AI_TIMEOUT_S`** (default `120`) — the
maximum SILENCE from the backend before a request fails.

* Idle watchdog (most calls): the timeout is applied per read, so any
  arriving chunk resets it — a slow-but-alive generation may run
  indefinitely, while a stalled or dead backend fails within `AI_TIMEOUT_S`
  of silence. There is deliberately no total wall-clock cap; `/ai stop`
  cancels an in-flight response. This covers streamed main-chat replies and
  ALL `complete_text` summary calls (`/summarize`, `/end_session` overview
  and merged log) — they run *streamed internally* (the full text is
  collected and returned), which matters for the merged log: its long hidden
  thinking phase plus long answer must not be bounded by a total-time cap.
* Total wait bound: plain non-streaming main-chat replies (`ask_ai`) deliver
  no bytes until the whole generation is done, so `AI_TIMEOUT_S` bounds the
  entire request there.

Raise `AI_TIMEOUT_S` (e.g. `300`) for models with long silent thinking
phases — the bound that applies to them is the wait for the FIRST chunk
(everything before it is silence). `AI_REQUEST_TIMEOUT` is still read as a
fallback alias for older `.env` files.

One thing to know:

* **LM Studio output cap**: some LM Studio versions silently stop generation
* **LM Studio output cap**: some LM Studio versions silently stop generation
  at roughly 10K–16K tokens regardless of the requested budget (open upstream
  bug, `finish_reason` stays `stop`, so it is undetectable). Short replies
  are unaffected; very long merged session logs may be cut. Watch for fixes
  in LM Studio releases.

## Bot behavior

| Variable | Description | Default |
|---|---|---|
| `CONTEXT_WINDOW` | Number of message rounds retained per channel | `10` |
| `BOT_PREFIX` | Prefix for non-slash commands | `!ai` |
| `CHAT_HISTORY_RESET` | Set to `clear`, `1`, `true`, or `yes` to wipe chat history on startup | *(empty)* |
| `MAX_INPUT_CHARS` | Hard cap on user prompt length (chars) | `50000` |
| `AI_RATE_LIMIT_MAX` | Max AI requests per user in the rate-limit window | `5` |
| `AI_RATE_LIMIT_WINDOW` | Sliding-window size for the per-user AI rate limit (seconds) | `60` |

## Persistence paths

| Variable | Description | Default |
|---|---|---|
| `CHARACTERS_FILE` | Path to `characters.json` | `<repo_root>/characters.json` |
| `HISTORY_PERSIST_FILE` | Where chat history + active-character picks are stored; set empty to keep history in RAM only | `<repo_root>/data/history.json` |
| `REMINDERS_PERSIST_FILE` | Where `/remind` reminders are stored so they survive restarts; set empty to disable persistence | `<repo_root>/data/reminders.json` |
| `SESSIONS_PERSIST_FILE` | Where session state (active session + queued next-session reminders) is stored so it survives restarts; set empty to disable persistence. Session notes files live under `SESSIONS_NOTES_DIR` (default `<KB_PATH>/session_notes/`) | `<repo_root>/data/sessions.json` |
| `SESSIONS_NOTES_DIR` | Where per-session folders live — point inside an Obsidian campaign vault for two-way sync (see below) | `<KB_PATH>/session_notes` |
| `WORLD_CONTEXT_FILE` | Campaign world-info file appended to **every** AI prompt (backlog #25): setting, party names, ongoing hooks. Re-read each turn; missing/empty = feature off. Start from `world.md.example` | `<repo_root>/world.md` |

## Knowledge base and RAG

Mechanics live in [RAG / Knowledge Base](./rag.md); this is the variable reference.

| Variable | Description | Default |
|---|---|---|
| `KB_PATH` | Path to knowledge base files | `<repo_root>/data/knowledge` |
| `CHUNK_SIZE` | Display-only: used to estimate "approx N chunks" in `/list_kb_docs`. The chunker itself uses fixed character-based limits and ignores this value | `2000` |
| `RAG_MAX_DOCS` | Max documents attached per RAG query | `4` |
| `RAG_MAX_CHARS` | Hard cap on RAG context characters sent to the LLM | `24000` |
| `RAG_WINDOW_LINES` | Lines above/below each match anchor | `80` |
| `RAG_RETRIEVAL_METHOD` | Retrieval strategy: `vector` or `keyword` | `vector` |

### Embeddings (split query/index path — no model swapping)

Query embeddings run **in-process on CPU**; index builds run on the GPU backend.
Same model both sides, so vectors are interchangeable — see rag.md for the
empirical verification and the fast reindex flow.

**Index-side serving (since 2026-10-25):** the GPU index embedder is the
`embedder-llama` compose service — official digest-pinned `ggml-org/llama.cpp`
server image, official `Qwen3-Embedding-4B-Q4_K_M.gguf`, OpenAI-compatible
`/v1/embeddings`, pinned to GPU 0 via `CUDA_VISIBLE_DEVICES=0` (same image,
pattern and pinning as `reranker-llama`; GPU 0 = the 4070 Ti SUPER since the
2026-11 GPU split — the 5070 is chat-only now; the old Ollama `embedder-qwen`
container is GONE from compose — it was renamed `tts-ollama` and deleted with
the TTS feature in 2026-11, backlog #81). The embedding rollback is therefore
the in-process path — `EMBED_BACKEND=local` + `INDEX_EMBED_MODEL=gpustack/bge-m3-GGUF`
+ `EMBED_URL` back to the chat backend — and it needs bge-m3 re-downloaded into
`hf-cache/` first. `EMBED_URL` points at the compose service name; loopback
`:8091` is host debug only. Renaming
`EMBEDDING_MODEL`/`INDEX_EMBED_MODEL` invalidates the vector cache and triggers
a one-time full reindex on next bot start (atomic swap keeps the old cache until
the new one is built).

| Variable | Description | Default |
|---|---|---|
| `EMBED_BACKEND` | `local` (in-process CPU query embeddings) or `remote` (legacy backend `/embeddings`) | `local` |
| `LOCAL_EMBED_MODEL` | In-process query-embedding model | `BAAI/bge-m3` |
| `EMBED_QUERY_INSTRUCT` | Optional English task instruction wrapping every QUERY for instruction-aware models (e.g. Qwen3-Embedding); documents are never wrapped; toggling needs no reindex | *(empty)* |
| `INDEX_EMBED_BACKEND` | Where index builds run: `backend` (GPU) or `local` (CPU) | `backend` |
| `INDEX_EMBED_MODEL` | Exact name the backend serves for `/embeddings` during builds (same model as `LOCAL_EMBED_MODEL`) | *(empty)* |
| `RAG_EMBED_BATCH_SIZE` | Docs per `/embeddings` call during index builds | `8` |

### Hybrid retrieval, query rewriting, attach floors

| Variable | Description | Default |
|---|---|---|
| `RAG_HYBRID_ENABLED` | Fuse dense + BM25 legs via reciprocal rank fusion | `1` |
| `RAG_DENSE_TOP_K` / `RAG_LEXICAL_TOP_K` | Candidate pool per leg before RRF fusion | `48` |
| `RAG_QUERY_REWRITER` | Low-confidence query rewriting (LLM rephrasings when the top score is weak) | `1` |
| `RAG_REWRITE_MIN_SCORE` | Similarity below which the rewriter triggers | `0.35` |
| `RAG_QUERY_MAX_EXPANSIONS` / `RAG_REWRITE_BUDGET_SECONDS` | Rewriter shape / wall-clock cap | `2` / `45` |
| `RAG_MIN_ATTACH_SCORE` | Opt-in dense-similarity floor before fusion (`0` = off) | `0` |
| `RAG_MAX_CHUNKS_PER_FILE` | Max chunks attached per file | `3` |
| `RAG_ATTACH_FLOOR` | Per-chunk score gate at attach time; lexical-only chunks always kept; safety net never yields empty context (`0` = off) | `0.50` |
| `RAG_ATTACH_FLOOR_SOURCE` | Which score the floor gates on: `dense` (cosine) or `rerank` (Qwen3 scores); when `rerank` but the reranker never scored, the gate falls back to dense cosine — with the DENSE-scale floor, not this one | `dense` |
| `RAG_ATTACH_FLOOR_RERANK` / `RAG_ATTACH_FLOOR_DENSE` | Per-SCALE floor values (2026-11 review R3): the value applied follows whichever score map actually ran. Unset = both follow `RAG_ATTACH_FLOOR` at call time. Measured scales: rerank ≈0.50 separates cleanly; qwen3-embedding-4b cosine does NOT (junk top 0.576 > relevant 0.45) — production sets `RAG_ATTACH_FLOOR_DENSE=0` (no gate without rerank scores) | *(follows `RAG_ATTACH_FLOOR`)* |
| `RAG_MAX_CHARS_PER_FILE` | Per-file char cap at chunk-selection time — distinct from the global `RAG_MAX_CHARS` attach budget (2026-11 review R9) | `24000` |
| `RAG_SIDECAR_CIRCUIT_COOLDOWN_S` | Circuit-breaker cooldown for connect-class failures (DNS gone / refused = stopped sidecar) on the embeddings and rerank endpoints: further calls fail instantly, retrieval answers lexical-only; HTTP 5xx keeps the normal retry ladder (2026-11 review R2a) | `10` |
| `RAG_IMAGE_MODE_LEXICAL_ONLY` | While the GPU-switch card is in `image` mode (sidecars stopped) skip the dense leg entirely instead of discovering the outage per call; the skipped leg is recorded as `retrieval_legs` in turn logs. `0` = keep attempting dense | `1` |

### Cross-encoder reranking (opt-in sidecar)

A cross-encoder (Qwen3-Reranker-4B, jina wire format) re-scores the fused
candidates and reorders them before attach; any failure degrades to the RRF
order. The 0.50 attach floor is calibrated against these scores — do not
shrink `RERANK_TOP_K` / `RERANK_MAX_CHARS` or the server's `-c` context
without re-running `scripts/rag_floor_probe.py`.

**Serving (since 2026-10-25):** pinned `llama.cpp` **container** on GPU 0
(`reranker-llama` service, official digest-pinned `ggml-org/llama.cpp` server
image; `Qwen3-Reranker-4B-Q4_K_M.gguf` self-converted from official weights —
community GGUFs had dropped the classifier head; see docs/internal/HANDOFF_RERANKER_LLAMA.md),
`--alias reranker-4b --reranking --pooling rank -c 2048` (~2.4 GB flat,
150-pair batch ~2.5 s). The bot reaches it on the compose network as
`RERANK_API_BASE=http://reranker-llama:8080/v1`; loopback `:8090` is host
debug only (llama.cpp's server has no auth — never bind to the LAN).
`RERANK_MODEL=reranker-4b` (the `model` field is required by llama.cpp,
ignored harmlessly by vLLM). Score scale ≈ probability (strong ≈ 0.9+, weak
≈ 0.2–0.5, irrelevant ≈ 1e-4) — the 0.50 floor still separates cleanly.
GPU pinning is `CUDA_VISIBLE_DEVICES=0` inside the container: the Windows
nvidia runtime exposes both GPUs to the container regardless of the compose
`device_ids` reservation (verified), and host-side `nvidia-smi dmon` SM
attribution for guest processes is unreliable under WDDM — verify placement by
VRAM delta, not SM%. The old vLLM container (`reranker-qwen`, `:8000`) stays
in compose as the rollback path but is profile-gated (`--profile vllm-rerank
up -d reranker-qwen`) — since the GPU split it must NOT run next to chat on
GPU 1. An already-created container from before the gate is an orphan: remove
it once with `docker compose down --remove-orphans`.

**GPU-0 modes (rag ⇄ image, since the 2026-11 GPU split):** the 4070 hosts ONE
mode at a time. **`rag` mode** (default steady state) = reranker + embedder
running (~6.4 GB combined — measured from the servers' own startup logs;
nvidia-smi is unreliable under WDDM retention). **`image` mode** = both stopped
and Studio's diffusion model loaded (~12.5 GiB). The `gpu-switch` compose
service (`scripts/gpu_switch_helper.py`, `GET/POST /mode`) owns the mode and
the bot drives it automatically around every painting window
(`GPU_SWITCH_URL`, see `bot_core.images`); while in image mode the bot degrades
gracefully: dense+BM25 retrieval, attach floor no-ops, nothing crashes. The
embedder is only needed when indexing new chunks — plain search reads
precomputed vectors. Manual CLI twin: `./scripts/gpu_switch.sh status|image|rag`
(prefers the helper, falls back to raw `docker compose`); the rag restore cycle
measures ~19 s end-to-end. The helper DERIVES its mode from live container
state (no stale state after a restart) and REFUSES an image-mode switch while
the image backend is unreachable, so a failed switch can never leave the 4070
with both RAG and the diffusion model down.

### Image generation (GPU-split backend, #42)

Chat and images live on **separate backends/cards** — the chat model is never
(evicted) swapped for an image model anymore. Rewriting runs on the chat backend
(Strata, full KB tools) **before** the 4070 switches into image mode; the switch
back to `rag` mode happens in a `finally` after every painting window.

| Variable | Description | Default |
|---|---|---|
| `IMAGE_MODEL` / `IMAGE_GGUF_FILENAME` | Studio diffusion repo + GGUF file (`""` = feature off) | *(empty)* |
| `IMAGE_INFER_URL` / `IMAGE_INFER_API_KEY` | Image backend (Studio) OpenAI URL + key; empty falls back to `INFER_URL`/`INFER_API_KEY` | `INFER_URL` fallback |
| `IMAGE_GPU_IDS` | GPU(s) the diffusion model loads onto (host Studio must be pinned to the same card) | `0` (4070) |
| `GPU_SWITCH_URL` | gpu-switch helper API; empty = **manual mode** (run `scripts/gpu_switch.sh image` yourself; the bot refuses to paint otherwise) | *(empty)* |
| `GPU_SWITCH_TIMEOUT_S` | Switch request timeout (covers stop + load + health) | `420` |
| `GPU_HEAL_ON_START` | Bot startup restores rag mode if a crash left the 4070 image-side (idempotent; `false` opts out) | `true` |
| `IMAGE_MODE_HOLD_S` | Hold window after a generation the **bot** switched for: the rag switch-back is deferred, back-to-back generations skip switch+load (a manual-mode window earns no hold) | `0` |
| `IMAGE_REWRITE_LOOKUP_WAIT_S` | How long a prompt rewrite that needs a **vault lookup** waits when the 4070 is painting: dense retrieval is skipped in image mode, so the lookup queues behind the generation window (its rag restore brings the reranker and embedder back). Past this cap it runs lexical-only. Findings the model fixes from its own words never wait. The measured wait for a real back-to-back pair was 3 s; the cap is the pathological case, and a degraded lexical lookup still finds the sheet — it just loses the reranker's ordering. | `180` |
| `IMAGE_REWRITE_AGENT_BUDGET_SECONDS` | Wall-clock cap for an **image rewrite's** agent loop, separate from `RAG_AGENT_BUDGET_SECONDS`: its answer turn is a plan a reasoning model writes at `IMAGE_REASONING_EFFORT` (~52 s median at medium), while the chat loop's turns only pick tools. Applies to the plan pass and the lookup/correction pass (there is ONE rewrite path since the v2 rewrite; the prose fallback is gone). | `120` |
| `IMAGE_DEFAULT_SIZE` / `IMAGE_MAX_SIZE` | Painting square (working set grows with resolution). **Measured 2026-12-06:** the same six-figure prompt at the same seeds painted the whole cast **4/4 seeds at 1280** and **2/4 at 1024** (the other two fused Romi and Bubo into one owl-faced hedgehog) — 1280 is ~33 s per paint against ~9 s, so the default STAYS 1024 by the owner's decision; 2048 (~78 s) completed a 3-figure frame 2/2 but did nothing for six figures and is not a setting to flip. Probe: `data/image_probes/2026-12-06_res1280/MEASURE.md` | `1024` / `2048` |
| `IMAGE_GEN_TIMEOUT_S` / `IMAGE_LOAD_TIMEOUT_S` | Per-image request / model-load readiness deadlines | `600` / `300` |
| `IMAGE_NEGATIVE_PROMPT` | What the model steers away from (user-requested text is NOT suppressed) | built-in default |

**Prompt composition (#84)** — the rewrite model returns a plan; `bot_core/image_prompt.py` writes the prompt, so these are budget knobs, not style knobs:

| Variable | Description | Default |
|---|---|---|
| `IMAGE_PROMPT_BASE_CHARS` | Budget for everything that is not a figure (style, scene, count line, lighting/palette/mood) | `1100` |
| `IMAGE_NPC_WRITEBACK` | Write the bot's INVENTED NPC looks into the vault (`Characters/Improvised NPCs.md`, beside the party sheet) and index the note, so the same bandit is painted the same way twice instead of four different bandits in one session. One dedicated note, never a character sheet; an existing line is never overwritten (delete a line to retire a guess). Measured 2026-12-06: run 1 invented `Snarl Fisk` and wrote the line, run 2's rewrite cited the note as its source and repeated the same look (`invented=[]`) | `true` |
| `IMAGE_PROMPT_CHARS_PER_FIGURE` | Extra budget per named figure. **620 since 2026-12-06** (was 420): `budget = min(max, base + per_figure × figures)`, so at 420 a six-figure party was capped at 3 620 and the ladder cut mood/palette/quirks every time — the 4 800 ceiling was unreachable below nine figures. Replaying all 162 plans of 2026-12-05: 420 → 132 cuts (106 in 3–8-figure plans), 620 → 51 (25), none over the ceiling | `620` |
| `IMAGE_PROMPT_MAX_CHARS` | Hard ceiling regardless of figure count. **4 800 since 2026-12-05** (was 3 600): at 3 600 an eight-figure party needed 18 clause cuts, two of them Marvin's machine body, and the repeat painted without them came back as the brass construct — the one with them as a furry animal. 4 800 = 1 100 + 420 × 8.8, so an eight-figure cast keeps its anchors whole; the per-figure floor still protects the thin block | `4800` |
| `IMAGE_PROMPT_FOREGROUND_FIGURES` | Figures painted in the front group; the rest get "behind them, smaller and softer" | `4` |
| `IMAGE_WEBP_QUALITY` | What delivered images are encoded as (backlog #88). Studio hands back a PNG of 2.5–3.6 MB; webp at this quality is **12–14 % of it with no visible difference** in the 2× crops measured on real renders (q92 11 % / 37.6 dB · **q95 13.7 % / 38.3 dB** · q100 18 % / 38.8 dB · lossless 48 % / exact; `method=6` costs 2.3–3 s to save 0.01 MB). One encoder (`bot_core/image_format.to_webp`) serves both delivery sites — `/image` attachments and the archived session moments. `0` = ship the PNG exactly as painted. Probe: `data/image_probes/2026-12-06_webp/MEASURE.md` | `95` |
| `IMAGE_PROMPT_MIN_FIGURE_CHARS` | **The per-figure floor**: the budget ladder may not cut a character's block below this. The measured shape (§22.1) is that the figure the renderer leaves out is the THIN one, and the old ladder reached its cap by shaving those same thin blocks — then reported them as thin. | `300` |
| `IMAGE_PROMPT_FRAME_SPLIT_AT` | A plan naming MORE figures than this is painted as several frames (delivered `1/2`, `2/2`) in ONE image-mode window, instead of one crowded prompt that starves a figure. **Measured 2026-12-05:** an 8-figure campfire lost Seta in **2 of 2** seeds unsplit and painted **8/8 in 2 of 2** as two frames (4/4 each); 7 figures painted 7/7 twice unsplit, so the campaign sets this to **7**. `0` = off. | `0` (off; this campaign writes `frames=7`) |
| `IMAGE_WORLD_RULE` | One sentence of **campaign data** saying what kind of beings this world has, said verbatim in the style sentence so an undescribed NPC is not painted as the wrong kind of being (§19–§20). The composer never reads it or reasons about it. Normally set in the profile file, not here; `IMAGE_ANIMAL_FLOOR` is still read as the old name. Set empty to drop the sentence | `""` (the profile file supplies it) |
| `IMAGE_REASONING_EFFORT` | Reasoning effort on **every** rewrite turn (tool-picking, plan answer, lookup). Measured: `low` 42.7 s median, `medium` 52.2 s, `high` 152.8 s — `medium` writes visibly more paintable detail, `high` buys nothing at 3.6× | `medium` |
| `IMAGE_REWRITE_MAX_TOKENS` | Output cap for those calls; thinking spends part of it and can truncate the plan, so it tracks the effort (`4096` at off/low, `6144` above). `0` = derive | `0` (derived) |

| Variable | Description | Default |
|---|---|---|
| `RERANK_ENABLED` | Enable the reranker sidecar | `0` |
| `RERANK_MODEL` | Model name for logs/display | *(empty)* |
| `RERANK_API_BASE` / `RERANK_API_FORMAT` | Sidecar URL + wire format (`jina` or `tei`) | — |
| `RERANK_INSTRUCT` | Task instruction sent per request (jina format only) | *(empty)* |
| `RERANK_TOP_K` / `RERANK_MAX_CHARS` | Candidates re-scored / chars fed per candidate (keep at calibration values) | `48` / `1200` |
| `RERANK_TIMEOUT_SECONDS` | Per-request timeout; raise to ~60 for large batches (wave-quantized inference) | `8` |
| `RERANK_USE_EXPANSION` | Also rerank against the first query expansion, keep max per chunk (fixes cross-lingual blindness) | `1` |

### Agent mode — tool calling over the KB

Optional bounded agent loop: the model may call KB tools (`search_kb`,
`read_section`, `list_sections`, `find_in_kb`, `list_sessions`) instead of
answering from attached context alone; independent calls in one turn execute
in parallel. Off by default — zero overhead when off.

| Variable | Description | Default |
|---|---|---|
| `RAG_AGENT_MODE` | `off` (fast path only) / `auto` (trigger: top rerank score below gate, enumeration phrasing, or "search the knowledge base") / `always` (every turn) | `off` |
| `RAG_AGENT_SCORE_GATE` | `auto` trigger threshold on the top rerank score (CRAG-style; calibrated: true hits ≥ 0.65, negatives ≤ 0.36) | `0.55` |
| `RAG_AGENT_BUDGET_SECONDS` | Wall-clock cap per agent turn (primary governor) — **chat RAG only**; image rewrites use `IMAGE_REWRITE_AGENT_BUDGET_SECONDS` | `45` |
| `RAG_AGENT_MAX_ITERATIONS` | Decision-turn cap (hard safety net) | `2` |
| `RAG_AGENT_MAX_TOOL_CALLS` | Total tool-call cap across the turn (hard safety net; cheap CPU tools + parallel batches make the budget the binding constraint) | `6` |
| `RAG_AGENT_SEARCH_TOP_K` | Snippet count for the agent's `search_kb` | `8` |

### Per-turn AI record logging

One self-contained JSON per `/ai` turn (prompt, retrieval, agent telemetry,
response, timings) for offline debugging; total — a logger failure never
breaks a turn.

| Variable | Description | Default |
|---|---|---|
| `AI_TURN_LOG_ENABLED` | Enable per-turn records (`0` = zero overhead) | `1` |
| `AI_TURN_LOG_DIR` | Folder for the JSON records | `logs/ai_turns` |
| `AI_TURN_LOG_KEEP` | Max files kept (oldest deleted) | `300` |

### Obsidian vault sync (#19)

Vaults kept as private GitHub repos are mirrored into the KB and re-indexed on a
periodic background loop — see [Obsidian Vault Sync](./obsidian-vault.md) for the
full setup guide (Obsidian Git plugin, tokens, two-way campaign vault).

| Variable | Description | Default |
|---|---|---|
| `OBSIDIAN_VAULTS` | Semicolon-separated `name=git_url` entries; each vault is cloned to `<KB_PATH>/<name>/` and pulled + incrementally re-indexed. Empty = feature off. Private repos use a token-embedded URL | *(empty)* |
| `OBSIDIAN_CAMPAIGN_VAULT` | Name of the two-way vault that holds session notes (its URL needs write access); must be one of the names in `OBSIDIAN_VAULTS` | *(empty — all one-way)* |
| `OBSIDIAN_VAULT_PULL_INTERVAL` | Vault pull/commit period in seconds; `0` = one startup pass only | `300` |

## Embed formatting

| Variable | Description | Default |
|---|---|---|
| `EMBED_FORMAT` | Render /ai replies as structured Discord embeds; set to 0/false/no for classic plain text | `1` |

Replies are requested non-streaming and delivered as embeds (title +
description + inline fields); long structured replies become multiple embed
messages, and tiny/unstructured replies fall back to plain text. See
[Embeds](./embeds.md) for details.

## Contextual sidecar maintenance loop (#52, #80)

| Variable | Default | Meaning |
|---|---|---|
| `CONTEXTUAL_BACKGROUND_FILL` | `0` | Run the contextual-retrieval fill as a standing maintenance loop (idle-delayed start, batch-paused so live `/ai` keeps working, resumable, re-embeds what it generates). With it off, only the one-shot coverage warning runs. |
| `CONTEXTUAL_FILL_INITIAL_DELAY_S` | `300` | Seconds after startup before the first round. |
| `CONTEXTUAL_FILL_BATCH_PAUSE_S` | `60` | Pause between fill batches. Each batch's fresh lines are re-embedded as they land (#77), so a small value makes the fill one continuous burst — set `5` when nothing else is embedding (the bot only embeds on `/kb add`, which the fill queue-jumps). |
| `CONTEXTUAL_REEMBED_WINDOW` | `256` | Chunks per mutation during a contextual vector repair (#80). Windows keep the index lock, the SQLite upsert and the stamp bounded, so `/upload_kb` and `/sync_kb` still work mid-repair and a restart resumes where it stopped. |
| `CONTEXTUAL_FILL_RECHECK_S` | `1800` | How often the loop re-reads sidecar coverage + the re-embed stamp and repairs what is missing. A complete index costs one index read per interval (no LLM call, no embedding, no log line). `0` runs rounds back to back. |
| `CONTEXTUAL_FILL_RETRY_S` | `60` | Short wait when a round could not run (embedder unreachable, offline script holding the cache, no index store). A failed round waits `×5`. |
| `CONTEXTUAL_FILL_MAX_ROUNDS` | `1000` | Hard cap on rounds per process, so a mis-set interval can never become a hot loop (`0` = unbounded). At the default interval the cap is ~17 days of uptime. |
| `CONTEXTUAL_FILL_LLM_TIMEOUT_S` | `90` | Bound on every chat call the fill makes (and on the model listing). The shared OpenAI client sets no timeout of its own — without this, one hung request looks exactly like a fill that never started. |
| `CONTEXTUAL_FILL_MODEL` | *(empty)* | Chat model used for generation, independent of `MODEL_NAME`. Generation needs *a* hosted model, not the campaign persona model. |
| `CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK` | `1` | If the configured model is not hosted by the backend, pick a hosted one (shortest id) instead of deferring the round. With `0`, or when `CONTEXTUAL_FILL_MODEL` names a model the backend does not serve, the round is deferred and the mismatch is logged. |

The coverage **warning** is always on, with or without the fill: if the sidecar
doesn't cover every indexed chunk (e.g. after new data was ingested) it is
logged — once per run, not once per interval — with the coverage and the fill
options. Offline twin: `scripts/contextual_reindex.py` (`--status` is a read-only
report of line coverage, vector coverage, lag and orphans; it is safe to run
while the bot is up).

**A round only runs when it can finish:** the loop first checks that the
embedding backend answers (`kb.embedder.probe_remote`, one 4 s GET on `/models`)
and that the chat model it intends to use is actually hosted (`CONTEXTUAL_FILL_MODEL`
or `MODEL_NAME`; `resolve_fill_model` lists the backend's models through the same
cache the `/ai` path uses). Lines without their re-embed are the half-done state
the fill exists to remove, so an unreachable embedder defers the whole round and
says why. GPU in `image` mode is the ordinary reason for that log line.

**Vectors follow the lines (#77):** the fill re-embeds each batch it generates
(`KBIndexStore.reembed_contextualized`), so a newly contextualized chunk is
vector-searchable with its framing instead of keeping a vector built from the
raw text. Successful refreshes are recorded in the sidecar's `__v__` stamp, which
is what tells the loop a chunk still needs repair — including a file that was
re-synced and got fresh raw vectors. To repair an index that was already filled
(lines present, vectors from before them): `scripts/contextual_reindex.py
--reembed-contextualized [--path-substring FEAT] [--reembed-only] [--prune-orphans]`
— with the **bot stopped**, because a live bot rewrites the cache from its stale
in-memory copy on shutdown (the loop meanwhile defers while the script's
`fill_heartbeat` is fresh, which keeps the two from writing the sidecar over
each other).

