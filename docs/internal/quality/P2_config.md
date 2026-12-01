# P2 — `config/` (sweep step 3)

Branch `qa/p2-config`, cut from the sweep trunk `refactor/quality-sweep` @ `c10e613`.
Files: `config/settings.py` (1063 → ~1100 LOC), `config/characters.py` (236 → ~300),
`config/__init__.py`, `.env.example`, 4 new test files (166 new cases).

Gates: `pytest` 1721 passed (baseline 1588) · `ruff check config/ tests/test_config_*` clean ·
`mypy config/` clean · repo-wide `ruff --select E9,F` unchanged at the baseline 31 (all in
frozen image-pipeline files) · coverage `config/` **92.8 % → 96.4 %** (`__init__` 100 %,
`settings.py` 97.4 → 100 %, `characters.py` 81.5 → 90.0 %). Floor raised, recorded in
`coverage_floors.json`.

---

## 1. A hand-edited `characters.json` could kill the bot at startup

`config/characters.py::load_characters` trusted the file's shape (measured against the
installed file, which is valid — the failure needed only a typo):

| file content | before | after |
|---|---|---|
| `{"characters": ["Vex", "Piper"]}` | `AttributeError: 'list' object has no attribute 'items'` | skipped, warning, 0 personas |
| `{"characters": {"Vex": "a fox rogue"}}` | `AttributeError: 'str' object has no attribute 'get'` | that persona skipped, the rest load |
| top level is a list / not JSON | traceback at import of the loader | warning, empty registry |

`load_characters` runs at `main.py:586` **before logging is set up**, so the traceback was the
only thing an operator saw, and it named neither the file nor the field.

`_CHAR_DISPLAY_MAP` was built from the same unvalidated dicts (`main.py:1178` reads it), so one
malformed entry could also break the *display-name* path independently of the persona path.

## 2. A persona's numbers reached the HTTP client unvalidated

`bot_core/ai_client.py` sends `temperature` straight through (`build_request_payload:294`) and
treats a truthy `max_tokens` as a cap (`:339-340`, `:492-493` — `effective = min(req, hard_cap)`).
Until this commit **no validation of any kind existed in the repository** for the persona fields
the image confirms (`characters.json`: `temperature` is a JSON number on all 4 personas,
`max_tokens` on none).

| persona value | before | after |
|---|---|---|
| `"temperature": "0.7"` (a string) | reaches the API; a Pydantic-validated client rejects the whole request → the persona answers with an error every turn | coerced to `0.7`, one log line |
| `"temperature": "warm"` | `TypeError: float() argument must be a string or a real number, not 'NoneType'` — **uncaught**, because `except (ValueError, TypeError)` never sees a `TypeError` from `float()` on a non-str input | clamped to `1.0`, warning |
| `"max_tokens": "4096"` (a string) | `TypeError`, same shape | coerced |
| `"max_tokens": {}` | `TypeError` | `0` (= unset), warning |
| `"temperature": 90` | unvalidated; `openai==2.21`'s `chat.completions.create` declares `temperature: Optional[float]` with no range bound, so **no local code rejects it** — it goes to the provider and comes back as a per-turn API error | clamped to 2.0, warning |

`temperature` is deliberately **not** coerced for a non-numeric input — `None` means "backend
default" and is a meaningful distinction from `0.0`, so a garbage value becomes `1.0` (the
midpoint) with a warning instead of silently becoming the backend's choice.
`max_tokens` is clamped to `[0, MAX_CALL_MAX_TOKENS]` with `0` = unset.

## 3. Two display names that differed only by case were resolved arbitrarily

`get_character()` scanned `_CHARACTERS` first and `_CHAR_DISPLAY_MAP` second. With a file holding
`Vex` and `VEX`, `_ensure_display("VEX")` = `"Vex"` collided with the real key
`"Vex"`: which persona answered `/character vex` depended on JSON order, silently. A
case-insensitive collision is now detected at load (`duplicate display name` warning, second
persona skipped) and the lookup prefers the **registered key**. `build_registry()` is the seam
tests use, so a collision is a warning rather than a crash (an operator fixing the file restarts
the bot).

## 4. A setting could parse fine and still break the feature it configures

`_safe_int`/`_safe_float` guard against "not a number". Nothing guarded against "a number that
breaks the thing it names". Three shapes, each verified against the consumer:

1. **A timeout of 0.** `httpx.AsyncClient(timeout=0)` really does set
   `connect=read=pool=Timeout(0)` (verified on the installed httpx), so
   `EMBED_TIMEOUT=0` failed every `/embeddings` call (`kb/embedder.py:136`),
   `RERANK_TIMEOUT_SECONDS=0` failed every rerank (`kb/reranker.py:100, :325`) — losing the
   reranker *and* the agent-mode score gate, with no log line — and `AI_TIMEOUT_S=0` failed
   every `/ai` turn. Floored to ≥ 1 s with a warning naming the variable (also
   `AI_HEALTH_CHECK_TIMEOUT`, `CONTEXTUAL_FILL_LLM_TIMEOUT_S`,
   `RAG_{AGENT,REWRITE,REWRITE_LOAD}_BUDGET_SECONDS`, `IMAGE_GEN/LOAD/GPU_SWITCH_TIMEOUT_S`).
2. **A count of 0 that quietly removed output.** `RAG_MAX_DOCS=0` → `top_n=0` → an answer with
   no document attached (`bot_core/ai_client.py:194, :804`);
   `LAST_SESSION_MAX_CHARS=0` while `LAST_SESSION_CONTEXT_ENABLED` still said "on";
   `SESSION_IMAGE_MAX_MOMENTS=0` asked the selection prompt for "AT MOST 0 moments" (every ended
   session quietly got no images); `MAX_INPUT_CHARS=0` refused every message;
   `RAG_MAX_CHUNKS_PER_FILE=0`, `RAG_WINDOW_LINES=0`. Not overridden — a zero budget can be a
   deliberate choice — but **said out loud at startup**. Negative is worse than zero in this
   family: `RAG_MAX_DOCS=-1` slices `[:-1]` and drops the *last* attached document.
3. **`CONTEXTUAL_FILL_INITIAL_DELAY_S`** was the only env read in the file outside the
   safe-parser family: `=5min` raised `ValueError` **at import**, the whole bot refused to start,
   and the traceback named neither the variable nor the file.

Plus one bound that existed but was not applied: the comment above
`IMAGE_DEFAULT_SIZE`/`IMAGE_MAX_SIZE` says "the transient diffusion working set grows with
resolution, so cap the default size", yet only an explicit `--size` was clamped
(`bot_core/images.py::resolve_size` → `[256, IMAGE_MAX_SIZE]`) while `images.py` uses
`size or IMAGE_DEFAULT_SIZE`. `IMAGE_DEFAULT_SIZE=4096` with `IMAGE_MAX_SIZE=2048` painted 4096.
`MAX` is now defined first and the default is bounded by it and reported. **Production values
(1024 / 2048) are unchanged.**

**Knobs whose ZERO this file documents stay untouched**, and
`tests/test_config_settings.py` pins both lists (parametrized over the names) so a later pass
cannot turn a documented "off" into a floor by accident: `AI_HEALTH_CHECK_INTERVAL`,
`IMAGE_MODE_HOLD_S`, `CONTEXTUAL_FILL_{BATCH_PAUSE,RECHECK,RETRY}_S`,
`CONTEXTUAL_FILL_MAX_ROUNDS`, `OBSIDIAN_VAULT_PULL_INTERVAL`,
`RAG_SIDECAR_CIRCUIT_COOLDOWN_S`, `RERANK_MAX_CHARS`, `SUMMARY_CALL_MAX_TOKENS`,
`IMAGE_PROMPT_MAX_CLAUSES_PER_FIGURE`, `CONTEXTUAL_REEMBED_WINDOW` (1 is a sane clamp, not a
feature floor), `GPU_KEEPALIVE_TIMEOUT_S`, `HISTORY_ROTATE_AFTER_S`.

Under the real `.env`, **no effective value changes at all** (verified by printing every pinned
knob from a clean import).

## 5. `CHAT_HISTORY_RESET` was read by a second boolean parser

`_history_reset_flag()` is a second bool-ish parser in a file whose `_safe_bool` docstring says
"this single helper is the one place that decides how bool-ish strings are read", and whose own
comment at the definition site calls it a boolean flag (§3.6). Measured:

| value | `_history_reset_flag` | `_safe_bool` |
|---|---|---|
| `on` | **False** | True |
| `y` | **False** | True |
| `t` | **False** | True |
| `clear` | True | **False** |
| `1` / `true` / `yes` | True | True |

So the one flag that **deletes chat history** was the one flag that ignored `on`, while `clear` —
a sentinel no other knob in the file uses — was the only reliable way to get what `on` says. It is
now `_safe_bool`'s token set plus the `clear` sentinel the knob has always accepted; garbage still
means "keep the history", which is the safe direction for a destructive flag.

## 6. `.env.example` had drifted from what `settings.py` reads

16 names read by `settings.py` had no line in `.env.example` — a knob nobody can see is a knob
nobody tunes: `EMBED_URL`, `EMBED_API_KEY`, `EMBED_QUERY_INSTRUCT`,
`INDEX_EMBED_FALLBACK_LOCAL`, `IMAGE_GEN_TIMEOUT_S`, `IMAGE_LOAD_TIMEOUT_S`,
`RAG_REWRITE_LOAD_BUDGET_SECONDS`, `CONTEXTUAL_REEMBED_WINDOW`, `ITEMS_DIR`,
`DEFAULT_ITEM_TABLE`, `SESSION_IMAGES_DIR`, `SESSION_MERGE_PROMPT`,
`STAT_BLOCK_FORMAT_RULES`, `SESSION_LOG_CHRONOLOGY_RULES`, and the two aliases
`AI_REQUEST_TIMEOUT` (→ `AI_TIMEOUT_S`) and `IMAGE_ANIMAL_FLOOR` (→ `IMAGE_WORLD_RULE`).
Each is now documented in its own section with its default and, where the behaviour is easy to
get wrong, the rule (query-side only; `INDEX_EMBED_FALLBACK_LOCAL=auto` only when the two model
names agree; `SESSION_IMAGE_MAX_MOMENTS=0` is not the feature's switch; the `*_FORMAT_RULES`
appendices REPLACE rather than add). No value in `.env.example` itself changed. The aliases are
documented as prose instead of their own assignment lines (setting an alias AND its primary is a
mistake) and pinned by an allowlist.

Three ratchet tests keep the two files together, including the inverse direction — `.env.example`
must not advertise a knob `settings.py` stopped reading, which is exactly what had happened with
`MAX_TOKENS`/`MAX_TOKENS_HARD_CAP`: the file said "no longer applied" while `settings.py` still
parsed them and nothing imported them (no import of either name exists anywhere in the repo).
Deleted.

## 7. `config/__init__.py` re-exported 19 setting values no importer used

Every caller in the repo does `from config import settings` or `from config.settings import X`;
none did `from config import KB_PATH`. That re-export is the exact hazard the module's own NOTE
warns about — an imported value is a **copy**, so a caller holding `KB_PATH` keeps the path the
import saw even after `config.settings.relocate_runtime_paths()` switches to the Obsidian vault
layout (a real runtime move, #51). Deleting `MAX_TOKENS` demonstrated the other half: the
re-export block made `import config` itself depend on names in `settings.py`
(`ImportError: cannot import name 'MAX_TOKENS' from 'config.settings'`). The package now exports
the character accessors and the two config modules.

---

## Deferred, with owners

| finding | where it actually lives | owner |
|---|---|---|
| `SESSIONS_PERSIST_FILE` is read directly in `bot_core/sessions.py:52` and `AI_HISTORY_PERSIST_FILE` in `bot_core/history.py:33` (`os.environ.get`), while `HISTORY_PERSIST_FILE` and `REMINDERS_PERSIST_FILE` go through `_persist_path()` — so empty-string semantics ("live in RAM") apply to two of the four paths and not the other two | `bot_core/sessions.py`, `bot_core/history.py` | **P3** (delivery/persistence) |
| `ai_commands.rate_limit_ok()` divides by `AI_RATE_LIMIT_WINDOW` and wraps `get_window` with `except Exception: return True` → `AI_RATE_LIMIT_WINDOW=0` is a `ZeroDivisionError` swallowed as "rate limit off" | `bot_core/ai_commands.py` | **P4** (AI layer) |
| `bot_core/prompt_profile.py` has no numeric clamp (only an upper bound on string length) and `resolve_image_reasoning_effort()` passes an effort string through unvalidated, so it reaches the backend's thinking parameter unchecked | `bot_core/prompt_profile.py` | **P11** (image pipeline; freeze-aware fix) |

## Corrections to my own earlier analysis

Worth recording, because the same mistake would distort a later pass:

- I first classified `_rag_int`'s `<= 0` clamp on `RAG_AGENT_MAX_TOOL_CALLS`/`MAX_TOOL_CALLS` as
  "three counts forced to 1, removing a documented off-switch". **Wrong**: reading the consumer
  showed `max_tool_calls` is an *iteration* count and `run_agent_loop:160-161` treats
  `budget_seconds <= 0` as unbounded, so 0 is not the off-switch there and 1 is a sane floor.
  Left unchanged.
- I first reported "`AGENTS.md` documents 48 knobs whose zero is the feature's off-switch". That
  number came from a regex that harvested every UPPER_SNAKE identifier on a line — including
  `IMAGE_PROMPT_MAX_CLAUSES_PER_FIGURE`, which genuinely documents 0 = off — so the list mixed
  real documented zeros with invented ones. The pinned lists in
  `tests/test_config_settings.py` are the corrected, hand-checked version.
- I first reported "`MAX_TOKENS` is documented in `.env.example` as an active knob". The file
  already said "(The old MAX_TOKENS / MAX_TOKENS_HARD_CAP variables are no longer applied.)" —
  the drift was only in the code still reading them.

## Suite note

One test failure appeared once under `--cov=config` and did not reproduce in the 7 subsequent
full runs (coverage-mode and plain). Not attributed. Candidates by real-clock dependence:
`tests/test_main_startup_guards.py` (spawns a subprocess and waits), `tests/test_background_tasks.py`,
`tests/test_channel_queue.py`. P13 (tests infra) to hunt it with repeated seeded runs.
