# P4 — the AI call layer (sweep step 5)

Branch `qa/p4-ai`, cut from the sweep trunk (`refactor/quality-sweep` @ `5c0b959`, the P3 tip).
Files: `bot_core/ai_client.py` (1501 → 1641 LOC), `bot_core/errors.py` (360 → 412),
`bot_core/agent_loop.py` (479 → 499), `bot_core/ai_runs.py` (74 → 73), `config/settings.py` (+34),
`.env.example` (+9), `bot_core/__init__.py` (3).

**9 defects fixed, 8 commits.** New tests: **51** — 38 in `tests/test_p4_ai_call_layer.py`, +3 in
`tests/test_prompt_budget.py`, +10 in `tests/test_config_settings.py` — plus one existing P1 test
rewritten because it pinned the behaviour this package changed (§3).

**The new tests were run against the pre-fix code** (the six production files checked out from
`5c0b959`, the test files left at their new state, whole suite re-run): **43 failed, 1768 passed** —
29 of the 38 new-file tests, 8 of the 10 settings tests, 3 of the 3 budget tests, the 2 extra budget
assertions, and the rewritten P1 test. The 9 new-file tests that pass on both arms are deliberate
guards that the fix did not break something that was already right:
`test_a_504_saying_timeout_is_still_a_timeout`, `test_a_failed_decision_turn_still_degrades_to_the_fallback`,
`test_ask_ai_still_recovers_from_a_param_rejection`, `test_zero_window_lets_every_request_through`,
and the four `TestRunRegistryStaysHonest` guards that were simply never covered before (§9). None of
them is a test that only passes on the new code by construction.

**The chain is bisectable and was verified commit by commit:** `571a63c` and `2b29cbd` ran the whole
suite (1769 and 1811 passed), the six commits between them ran the AI surface
(`test_p4_ai_call_layer`, `test_prompt_budget`, `test_ai_command`, `test_p1_6_7_ai_retry`,
`test_p1_8_empty_choices`, `test_config_settings`, `test_agent_loop`) and each was green
(182 · 192 · 196 · 199 · 209 · 215 passed). Two findings had to be committed together because they
share code rather than sitting side by side: **§1+§2** (the import cycle lived *inside* the
classifier's 429 branch, so the taxonomy move and the rule ordering are one hunk group), and
**§3+§4** (`_call_completion_with_retry` gains the `reasoning_effort` pass-through in the same group
of lines where `ask_ai`'s inline copy is deleted — separating them produced a commit whose end-to-end
tests failed for the *other* commit's reason, which is the signal that the split was artificial).

**Gates.** `pytest` **1811 passed** (trunk gate: 1760) · coverage of the four package files against
their recorded floors (`docs/internal/quality/coverage_floors.json`, `P4_ai`):

| file | floor | now | Δ |
|---|---|---|---|
| `bot_core/ai_client.py` | 86.5 | **91.2** | +4.7 |
| `bot_core/errors.py` | 93.7 | **95.3** | +1.6 |
| `bot_core/agent_loop.py` | 94.3 | **94.5** | +0.2 |
| `bot_core/ai_runs.py` | 73.1 | **100.0** | +26.9 |
| **package** | **88.8** | **92.7** | **+3.9** |

(976 statements, 71 missing.) · repo-wide `ruff check .` **unchanged at the baseline 31** errors, and
every file this package touched (4 production, 3 test, settings) is individually clean under it ·
`mypy bot_core commands kb utils config` **89 errors in 12 files → 83 in 11**: `ai_runs.py`,
`errors.py` and `agent_loop.py` appear zero times in the list and `ai_client.py` went from 5 errors
to 1 (most of the drop is one signature, §6) · prod `except Exception` sites in the four files
**20 → 20** (unchanged: this package narrowed *which* exceptions are caught rather than adding
nets) · function-level imports inside `ai_client.py` **19 → 13**.

LOC went **up** by ~210 across the four files. As in P3, that is mostly the reason a rule exists,
plus one new error class and one new knob. Two blocks went **down**: the duplicated reasoning
fallback (§4) and the classifier's imports (§1).

**Caveat carried from the baseline:** the sandbox runs **Python 3.14** while `pyproject.toml` sets
mypy `python_version = "3.12"` and the real dev env is the Windows `.venv`. The one signature change
here (`Sequence[Mapping[str, Any]]`) is ordinary typing, but the mypy delta should be re-run in the
`.venv` before this package is called strict-clean.

---

## 1. The error taxonomy imported the module that imports it

`bot_core/errors.py` — the module `ai_client` calls to classify its failures — imported
`bot_core.ai_client` **twice, both times from inside function bodies**:

```
160:    from bot_core.ai_client import RateLimitError     # guarded by try/except ImportError
215:    from bot_core.ai_client import RateLimitError     # inside the 429 branch: UNGUARDED
```

The second is the defect. `classify_ai_error`'s own docstring says *"The classifier is a pure
function: it never raises — callers decide how to handle a returned RateLimitError"* — and one of
its branches could raise `ImportError` instead. A cycle is not only a style problem here: it made
the one function that is supposed to be total depend on a 1500-line module loading first, and it
made the cycle invisible to a module-level import audit.

`RateLimitError` now **lives in `bot_core/errors.py`** and `ai_client` re-exports it
(`from bot_core.errors import RateLimitError as RateLimitError` — the explicit-re-export form; a bare
import makes the name private to the module for type checkers, which mypy then reports).
`bot_core/__init__.py` imports it from its new home. The move also completes the taxonomy: every
other category is an `AIError` subclass with a `category` and a `user_message`, and the rate-limit
case was a bare `Exception` with neither — which is why `classify_ai_error` had a special rule to
exempt it from its own `isinstance(exc, AIError)` rule. `(user_id, retry_after)` and the message
text are unchanged, because handlers show `str(e)`.

`bot_core.RateLimitError is bot_core.errors.RateLimitError is bot_core.ai_client.RateLimitError` is
asserted, so the old import path cannot silently become a second class. The cycle itself is pinned
by an AST test that walks every `import` in `bot_core/errors.py` and fails if `bot_core.ai_client`
appears at any depth — function bodies included.

The cycle named in the sweep brief (`ai_client ↔ errors`) is now one-directional: `errors` imports
stdlib + `config.settings` only. The payoff is measured on the caller: `ai_client` used to re-import
the taxonomy from **six function bodies** (`classify_ai_error`, `extract_reply_text` ×2,
`_parse_retry_after`/`_extract_retry_after`, `AIBackendError`/`AIResponseTruncatedError`) — those
nested imports existed to dodge the cycle. They are now ordinary module-level imports
(`bot_core/ai_client.py:56-68`), which is why its function-level import count went 19 → 13 while
`errors.py` went to zero imports of its caller. No test patched the taxonomy at its source, so no
patch target moved (`grep` over `tests/` for `bot_core.errors.` patches: one docstring mention only).

## 2. A 429 was classified by its prose, not its status code

The rules in `classify_ai_error` ran in this order: already-classified → **timeouts (type name or
the words "timed out"/"timeout" in the message)** → model-not-found → BadRequest → backend-down →
**429, last**. A saturated llama.cpp / llama-server answers 429 with body prose that *mentions a
timeout* ("timed out waiting for a slot" is its queue-saturation wording). The prose rule won:

* the turn was filed as `TimeoutError`, and the user was told the backend was slow when it had said
  "slow down" in words;
* the `Retry-After` header the same module had already parsed for its own message was discarded;
* `except RateLimitError` in the handlers never saw it, because the classifier had renamed it.

The 429 rule now sits **directly after the already-classified rule, above the type-name and prose
rules**, and it carries the parsed header. The reorder is bounded to 429: a 504 whose body says
"Gateway timed out after 60s" is still `TimeoutError` (pinned), and a genuine
`openai.APITimeoutError` is still a timeout. Ordering is the whole fix, so the pin is an ordering
test against a fixture whose status code and prose disagree — plus a guard that the retry helper and
the classifier agree that the same exception is a rate limit.

## 3. The retry helper ignored the `Retry-After` it had already parsed

`_call_completion_with_retry` slept a fixed `_COMPLETION_RETRY_BACKOFF_S * 2**attempt` (1.5 s, 3 s)
for **every** transient failure — including 429, whose `Retry-After` `errors._parse_retry_after`
(and its 5 s / 120 s clamp, added in P1 #6) had already turned into a number for the *user message*.
So the bot told the user "try again in 44 s" while it re-sent the request 1.5 s later.

New single rule, `_retry_wait_before_retry(exc, attempt)`:

| shape | wait |
|---|---|
| transient, not 429 | `1.5 · 2^attempt` (unchanged) |
| 429 with `Retry-After` | the backend's number, floor-clamped (a 4 s header is paid as 5 s) |
| 429 with no header | the plain backoff (the parser's fallback is deliberately not clamped upward) |
| 429 asking for more than `_COMPLETION_RETRY_429_MAX_WAIT_S` = 20 s | **no retry at all** — surface the backend's own message now |

The bound is the reason this is not just "sleep what the header says": `AI_MAX_CONCURRENCY`'s slot is
**process-wide** (`_ai_slot`, P3 §6), so paying a 60 s Retry-After inside a completion call stalls
every other channel's turn. Declining buys an honest "try again in 60 s" instead of a doomed request
1.5 s later. Both arms are pinned at the unit level *and* end-to-end: the 60 s case asserts
`create.await_count == 1` **and** `sleeps == []`; the 4 s case asserts `await_count == 2` and
`sleeps == [5.0]`.

**One existing test changed.** `test_429_with_header_surfaces_header_retry_after` (P1 #6) patched
`_COMPLETION_RETRY_BACKOFF_S` to 0.01 to keep the test fast — which is exactly the knob the new rule
no longer uses for 429. It now records the sleep instead of performing it and asserts `sleeps ==
[7.0]`: the backend's number, not a guess. The original assertion (`retry_after == 7`,
`await_count == 2`) is untouched. Suite time is also down: that test used to really sleep ~7 s.

## 4. Two reasoning-parameter fallbacks, with different retry rules

`ask_ai` carried an **inline copy** of the reasoning fallback next to the shared
`_create_with_reasoning_fallback`. The copy retried **any status < 500** — including 401 and 403,
which the shared helper deliberately excludes because dropping a parameter cannot fix a rejected key.
Live evidence for that exclusion is in its docstring (Studio "Invalid token payload" 401): a 401 hit
through `ask_ai` produced a **second full completion request** against a key the backend had already
refused. The copy is gone; the retry helper calls the shared implementation, and a source-count test
(`src.count("retrying once without it") == 1`, and not inside `ask_ai`) pins that it was deleted and
not merely abandoned.

Merging them exposed a second defect in the shared helper, which the merge test caught rather than
the reading: its gate was `status < 500 and not in (401, 403)`, so a **429** was treated as "the
backend rejected my `extra_body`" and re-sent without it. That is wrong twice over — it burns the
request the backend just asked us not to burn, *and* it hides the rate limit from
`_call_completion_with_retry`, the layer that knows what a 429 means. The gate is now
`status in (400, 422)`: only a request-validation rejection can plausibly be the parameter. A 429
with reasoning enabled reaching the helper is asserted to make **one** request and propagate.
`404` also stopped triggering it (a missing model is not a rejected parameter).

The recovery the inline copy existed for still works and is pinned on the merged path: a 400
`unknown parameter enable_thinking` → second call with no `extra_body` → answer.

## 5. `AI_RATE_LIMIT_MAX=0` was a crash, not a limit

`_SlidingWindowRateLimiter.check` ran

```python
if len(timestamps) >= self._max:      # with _max == 0 this is ALWAYS true
    earliest = min(timestamps)        # …on a window that is empty on the first request
```

so `AI_RATE_LIMIT_MAX=0` (a knob `.env.example` advertises) died with
`ValueError: min() iterable argument is empty` on the **first request of every user**, on a path
with no `except` in front of it. The limiter itself had **no direct test before this package** — only
indirect coverage through `test_ai_command.py` — which is how a crash in the hot path of every AI
request survived to the sweep.

`check` now refuses a `max <= 0` configuration the way a limit is refused (`RateLimitError`,
retry-after = the window) and the two knobs went through `_loud_zero` in `config/settings.py`, so
the boot log says what each zero does: `MAX=0` refuses every AI request, `WINDOW=0` lets every
request through (no hit survives a zero window). Both values are kept — an operator who set 0 meant
something; the silence is what is removed. Five limiter behaviours are pinned directly now
(zero max, zero window, a normal pair tripping with a sane retry-after, per-user isolation).

## 6. The prompt budget under-counted the prompt it was trimming

`_apply_prompt_budget` claimed to estimate "the *exact* same message shapes" the request builder
assembles. It did not:

```python
total += sum(len(m.get("content", "")) for m in hist)              # RAW stored contents
total += len(_append_user_message(username, user_message, ctx))    # no session_context
```

Two real parts of the prompt were invisible to the arithmetic: the history block's rendered overhead
— `_render_history_block` wraps the turns in `<history_context>`, an instruction line telling the
model not to re-answer them, and a `<turn>/<user>/<assistant>` tag pair per turn — and the
`[Previous session context]` block, up to `LAST_SESSION_MAX_CHARS` (4000 by default). The estimator
now runs the **same two assemblers the request builder uses** (`_render_history_block(hist)` and
`_append_user_message(…, session_context)`), so the number is the sum of what is sent.

This is a budget that trims history and RAG documents to stay under the model's context window, so
an under-count is precisely the way it can miss — the overhead was measured at 200–320 chars for
real history fixtures in `TestWhatTheEstimatorCounts`, and `LAST_SESSION_MAX_CHARS` is 4000.

**The proof that the old arithmetic was load-bearing:** the existing trimming tests had budgets of
200–300 chars and asserted "the oldest messages are dropped, the newest survive". With an honest
estimate, the history *block* does not fit at those numbers at all — the fixtures were raised to
180–700 chars in the same commit, with a note in the module docstring saying why. "Some history
survived" was only ever true because the wrapper was invisible.

Same function, second defect: when it dropped a RAG document it did `names = names[:-1]` while
rebuilding the context with `_build_rag_context(docs)`. Dropping a document **frees budget**, so a
document the first build skipped for size can come back in — and `names` then described a set of
documents the rebuilt context no longer contained. `names` is what the answer's "Sources" line, the
turn record and every later prompt audit are read from, so it now comes from the rebuild. Pinned by
`test_dropping_a_doc_that_was_never_attached_keeps_names_true`.

Third, the log that contradicted the prompt: `_build_rag_context` logged
`RAG: Attaching N KB document(s): [...]` **before** its own per-document char filter, so the line
named documents the very next loop skipped. It now logs after the filter, listing only what went in
— and because the budget ladder rebuilds through the same function, the *last* "Attaching" line in a
turn's log is the one that describes the prompt that was sent.

One typing consequence, recorded because it changed another package's numbers: `_render_history_block`
takes `Sequence[Mapping[str, Any]]` now (it only ever reads). That single signature removed a
TypedDict-union cascade across `ai_client.py` and is most of the mypy drop in §Gates.

## 7. Agent mode: the persona's temperature, and asking a failed fallback twice

**Temperature.** `_run_agent_turn` built its request kwargs with `model`, `messages`, `stream`,
`timeout` — and **no `temperature`**, while the fast path sends `ctx.temperature`. The same
character therefore sampled differently depending on whether the question tripped the agent trigger,
and a character configured for 1.0 ran at the backend's default on exactly the turns where it was
doing multi-step knowledge work. Every turn of the loop now sends `ctx.temperature` (asserted for
all turns, together with the timeout).

**The double ask.** `run_agent_loop`'s last-resort net called `_finish_with_fallback` again when the
fallback itself had already failed. A decision turn that raised and a fallback that raised produced
**three** completions for one turn — decision, fallback, fallback-of-the-fallback — each with its
own idle timeout to burn before the user saw anything. The net now counts fallback attempts
(`fallback_attempts`) and, when one already failed, logs it and returns the static message the inner
handler returns anyway. Pinned both ways: `len(calls) == 2` (one decision + one fallback) with the
expected answer, and a test that the degradation path itself still degrades when only the decision
turn fails.

## 8. `complete_text` had no total wall-clock ceiling

This is the defect the sweep brief deferred **to P4** (row 2 of "the four deferred defects"). The
settings comment said *"deliberately NO total wall-clock cap … /ai stop is the escape hatch"* —
true for `/ai`, false for the calls `complete_text` serves, which have no user watching and no stop
button: `/summarize`, `/translate`, `/ocr`, the `/end_session` recap and merged-log merge, session
highlight selection, contextual sidecar generation. Backlog #88 records the live shape (SESSION_12):
recap **4 m 53 s**, merged log **15 m 26 s**, neither bounded, and the merged call outlived the
interaction token that was waiting for it. `AI_TIMEOUT_S` bounds **silence**, so a backend that
keeps producing tokens is never cut off — the exact failure shape the logs show.

New third clock, `AI_CALL_DEADLINE_S` (default **1200 s**), enforced in `complete_text` between
stream chunks:

* `errors.DeadlineExceededError`, category `deadline` — deliberately **not** `TimeoutError`, which
  means "the backend went silent"; the user-facing line is
  `⏱️ That request ran past its 1200-second limit and I stopped it. …`
* a `log.warning` naming the model, the elapsed time and which knob it hit, then the friendly
  `ValueError` every summary call site already falls back on;
* the stream is closed on the way out (asserted), so the connection is released;
* `deadline_s=` per call, `AI_CALL_DEADLINE_S` when the caller is silent, **0 = no ceiling** (the
  documented opt-out, pinned so it is not warned about);
* parsed with `_positive_float(…, minimum=0.0)`, so a **negative** value is a typo that is raised to
  "no ceiling" **out loud**, and the deliberate zero says nothing;
* it is **not derived from `AI_TIMEOUT_S`** and lowering one does not move the other (AGENTS.md: two
  clocks, and the wait consumes neither) — pinned by a test that sets both to different values.

The default is a measurement, not a guess: the worst legitimate call the logs record is 926 s
(15 m 26 s), so 1200 s leaves it intact and cuts a runaway. The brief sketched "a per-caller deadline
for the three summary sites"; the shape landed as one default plus the `deadline_s=` parameter —
nothing measured today argues for three different numbers, and P5 can pass one per site if the
session calls ever need it. That deviation is stated rather than buried.

Two bugs in my own new code were caught by these tests before commit and are recorded because they
are the reason the tests exist: `DeadlineExceededError.__init__` forwarded a stray `**kw` to
`AIError` (now an explicit `user_message` parameter), and `complete_text` called it with
`elapsed=` instead of `elapsed_s=` — which surfaced in production as
`AI request failed (unknown): … unexpected keyword argument`, i.e. the ceiling firing as a crash.

## 9. `clear_run`'s optional task was the one way to unregister the wrong run

`bot_core/ai_runs.py` is the whole implementation behind `/ai stop`. `clear_run(channel_key, task)`
guards against a late `finally` unregistering a *newer* run (a rapid stop→restart) — but `task` was
optional, and `clear_run(channel_key)` popped whatever was registered: the exact accident the guard
exists to prevent, available as a one-argument call. No production site ever used it (`ai_command.py`
×2, `main.py` ×1 all pass the task). The parameter is now required and the branch is gone.

This file was the package's weakest coverage (73.1 %): the two uncovered blocks were **`cancel_run`,
the function `/ai stop` exists to call**, and the stale-clear guard. Six tests cover them now —
cancel cancels the registered child and forgets it, an idle channel reports "nothing to cancel", a
finished run is not reported as cancellable, cancelling one channel never touches another (each child
records its own cancellation), the stale `finally` keeps the newer run registered, and the signature
guard above. The file is at **100 %**.

---

## What was checked against the library, not assumed

* `openai` SDK shapes used by the fixtures: `APIStatusError(message, response, body)` per status
  class, and `APITimeoutError(request)` — which carries **no** `status_code`, which is why a 504
  fixture is built as `InternalServerError` with a 504 response instead.
* `httpx.Response(status_code, request=…, headers=…)` so `Retry-After` is reachable by both
  `_extract_retry_after` paths (`.headers.get`, `getattr(exc, "headers")`).
* `inspect.signature` for the `clear_run` contract, `ast.walk` for the import-cycle guard,
  `inspect.getsource` for "the inline copy is gone".

## Left alone, deliberately

* **`ask_ai` / `ask_ai_stream` still have no total ceiling.** Idle semantics + `/ai stop` is the
  documented contract for the interactive paths and #88's fix made the delivery independent of the
  clock. Re-checked: every `complete_text` call site in `commands/` and `bot_core/` inherits the
  ceiling; no interactive site does.
* **`MAX_INPUT_CHARS` enforcement stays in `ask_ai` only** (`_truncate_user_message` exists for
  `complete_text` but is not called there). Whether a `/summarize` of a 400 KB paste should be
  truncated or refused is a product decision → written into the P9 findings, not decided here.
* **`_AIRequestContext` stays a plain dataclass** and `_run_agent_turn` keeps building kwargs by
  hand. Restructuring it is a P10/P13 concern; behaviour is what this package was for.
* **`AI_MAX_CONCURRENCY` is not re-tuned here.** The 429 bound in §3 is what protects the slot; the
  number itself is a live-load decision.
* **`kb.retrievers` / `kb.tools` are untouched** even though `ask_ai` reaches into them — P7's
  boundary, listed there in the plan.

## Live checkpoint (host side — one command per item, optional)

Nothing in this package needs the GPU or a live backend to be *correct*, but two claims are about
the real Strata backend and worth one boot of confirmation on the host:

1. **A real 429 is filed as a rate limit and paid honestly.** With the bot up, send `/ai` requests
   faster than `AI_RATE_LIMIT_MAX` from one user (default 5/60 s). Expect: the user sees
   `⏳ You're sending messages too quickly. Try again in Ns.`; the log shows
   `429 retry-after: header=… -> Ns` **only** when the backend sent a header, and never a
   `TimeoutError` classification for a 429.
2. **The ceiling fires and is legible.** Temporarily set `AI_CALL_DEADLINE_S=30` in `.env`, rebuild,
   run `/summarize` on a long channel, then set it back to 1200. Expect a
   `complete_text(…): stopped after … — the call exceeded its 30s total ceiling
   (AI_CALL_DEADLINE_S; set that knob to 0 to disable the ceiling).` warning, a
   `AI request failed (deadline): …` line, and the channel getting the friendly
   `⏱️ That request ran past its 30-second limit…` rather than a hang.

`docker compose up -d --build` on the host is the only build step; the sandbox cannot run compose.

## Decisions made in this package (no question asked; veto any of them)

1. **`RateLimitError` moved rather than the import hoisted.** Hoisting the import would have kept a
   leaf importing its caller and left the taxonomy incomplete; the move is 3 lines at the call
   surface and both import paths are pinned to one object.
2. **A 429 asking for > 20 s is declined rather than paid** — because the AI slot is process-wide.
   `_COMPLETION_RETRY_429_MAX_WAIT_S` is a named constant, not inline, so a load test can move it.
3. **The reasoning-fallback gate narrowed to 400/422** rather than "4xx except auth", because 429 and
   404 are not parameter rejections and the merge test showed 429 being eaten.
4. **One deadline knob (`AI_CALL_DEADLINE_S`) with a per-call override parameter**, instead of three
   per-site knobs — no measurement today separates the three summary sites. Deviation from the
   brief's wording, stated in §8.
5. **`AI_RATE_LIMIT_MAX=0` refuses cleanly instead of crashing, and the knob keeps its value.** A
   floor (`max(1, …)`) would have overridden an operator's explicit 0; the limiter's own refusal is
   the honest reading of "no requests".
6. **Existing test budgets in `test_prompt_budget.py` were raised** rather than the estimator's
   history overhead left uncounted. An existing test that only passes because a measurement is
   missing is a test of the bug.
7. **`clear_run`'s `task` made required** rather than documented. The unexercised branch was the
   footgun itself; three production call sites already pass the argument.
