"""Bounded tool-calling loop for agent mode (#39, research doc §3.3).

Shape (per activation):

    system (persona + tool protocol) + history block + user question
      │  ≤ RAG_AGENT_MAX_ITERATIONS decision turns (non-thinking, fast)
      │  ≤ RAG_AGENT_MAX_TOOL_CALLS tool executions total
      │  ≤ RAG_AGENT_BUDGET_SECONDS wall clock for the whole loop
      ▼
    final answer turn (normal reasoning settings) — OR, on ANY cap / parse
    failure / timeout: single-turn fallback with the best context gathered
    so far (the tool transcript already contains every result).

Decision turns send the backend's "reasoning off" extra_body (fast + no FM6
reasoning leak); the final answer turn sends none (model default). Tool
results are appended as OpenAI-style ``role:"tool"`` messages.

The completion callable is injectable so the whole loop is unit-testable
with a scripted fake client (tests/test_agent_loop.py). Protocol::

    await complete(messages: list[dict], model: str, *, thinking: bool)
        -> str   (reply text)

``thinking=False`` on decision turns (fast, no reasoning leak); True on the
final answer / fallback turn (the caller's normal reasoning setting).
Every failure path degrades to the single-turn fallback — the loop never
raises for backend/tool errors.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Protocol

from kb.tools import (
    TOOL_RESULT_CAP,
    Evidence,
    ToolCallParseError,
    ToolResult,
    execute_tool,
    parse_tool_call,
    parse_tool_calls,
    tool_prompt_block,
)

log = logging.getLogger(__name__)


def _is_tool_call(text: str) -> bool:
    """True when the text IS a valid tool call (not merely mentions one)."""
    try:
        parse_tool_call(text)
        return True
    except ToolCallParseError:
        return False


# Markers of a BROKEN tool-call emission: the model mixes its XML function-
# calling instinct with our JSON protocol (observed live 2026-10-28: a rewrite
# turn answered `< tool_call>{"search_kb"}< parameter=query>…</tool_call>` —
# unparseable, yet long enough to pass the plain-answer length gate and get
# painted verbatim). Prose never contains these.
# Both slash widths — the model emits either (observed live 2026-10-28).
# Space-COLLAPSED tag shapes: the model emits the tags with a stray space
# (``< tool_call>``) but may also emit them tight (``<tool_call>``), and log/
# console renderers can widen or drop characters. Matching on the collapsed
# form (all whitespace removed) covers every spacing/width variant at once —
# prose never contains these tag shapes, so zero false-positive risk.
_FRAGMENT_MARKERS = (
    "<tool_call", "<" + chr(0x2F) + "tool_call>", "<" + chr(0x2044) + "/tool_call>",
    "<parameter", "<" + chr(0x2F) + "parameter>",
    '"tool":', "'tool':",
)

def looks_like_tool_call_fragment(text: str) -> bool:
    """True when *text* is (or contains) a mangled tool call — not an answer.

    Catches what :func:`_is_tool_call` cannot: syntactically broken calls
    (mixed JSON/XML, truncated JSON) that fail to parse but are clearly the
    model attempting the protocol. Also flags text that is bare JSON/JSON-
    array at all — a real answer never starts with ``{`` or ``[``.

    The tag markers are matched on the NORMALIZED form: the model emits the
    tags as literal ``<tool_call>`` (and sometimes with stray spaces), while
    log/console rendering can widen the angle brackets (observed live
    2026-10-28: a ``<tool_call>["{\\\"tool\\\": …}"]`` turn sailed through
    every marker because the stored text carried U+FF1C/U+FF1E — the guard
    saw ``＜tool_call＞`` and matched nothing). Normalizing both bracket
    widths + collapsing inner spaces makes the check width- and spacing-
    agnostic; prose never contains these tag shapes.
    """
    t = text.strip()
    if any(m in t for m in _FRAGMENT_MARKERS):
        return True
    # Also collapse every ZERO-WIDTH character: the model (and some log
    # renderers) interleave U+200B/U+FEFF inside tags — ``<\u200btool_call>``
    # defeats a plain substring match while being visually identical.
    n = (t.replace("\uff1c", "<").replace("\uff1e", ">")
           .replace("\u2039", "<").replace("\u203a", ">"))
    n = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", n)
    if any(m in re.sub(r"\s+", "", n) for m in _FRAGMENT_MARKERS):
        return True
    return t.startswith(("{", "["))


def _strip_tool_json(text: str) -> str:
    """Remove JSON objects carrying a 'tool' key (fenced or bare)."""
    decoder = json.JSONDecoder()
    out: list[str] = []
    i = 0
    while True:
        j = text.find("{", i)
        if j == -1:
            out.append(text[i:])
            break
        try:
            obj, end = decoder.raw_decode(text[j:])
        except json.JSONDecodeError:
            out.append(text[i:j + 1])
            i = j + 1
            continue
        if isinstance(obj, dict) and "tool" in obj:
            out.append(text[i:j])
            i = j + (end - j)
        else:
            out.append(text[i:j + 1])
            i = j + 1
    return " ".join("".join(out).split())

# A decision turn with NO tool call is treated as the final answer only when
# it looks like one (not a bare JSON fragment and at least this many chars).
_MIN_ANSWER_CHARS = 40

class CompletionFn(Protocol):
    """One backend completion: (messages, model, *, thinking) -> text."""

    def __call__(self, messages: list[dict[str, Any]], model: str,
                 *, thinking: bool) -> Awaitable[str]: ...


@dataclass
class AgentTurnMeta:
    iterations: int = 0
    tool_calls: list[str] = field(default_factory=list)
    # R8 (review 2026-11): tool_calls alone is only "search_kb x3" — which
    # directory/scope/section each call asked for is exactly what debugging a
    # miss needs. Parallel to tool_calls; written to the JSONL turn record.
    tool_calls_detail: list[dict[str, Any]] = field(default_factory=list)
    fallback: bool = False
    fallback_reason: str = ""
    gathered_context: str = ""   # best-so-far context (search + reads)
    #: What the tools actually RETURNED, as data (file/section/text/kind). The image
    #: composer used to rebuild this by scraping `gathered_context` — the mechanism
    #: that let a search QUERY read as evidence about a character (analysis §19).
    evidence: list[Evidence] = field(default_factory=list)
    # (name, canonical-args) of every call already run in THIS loop. A repeat
    # costs a full model turn and returns content the model already has — see
    # the refusal below.
    seen_calls: set[tuple[str, str]] = field(default_factory=set)


# Forced-answer messages repeat the gathered context INLINE so the model
# cannot lose it in a long transcript (observed live 2026-10-28, #42: after
# one failed read + one successful search_kb, the nudged final turn wrote
# from memory — invented animals — instead of the searched Visual Anchors).
# The block duplicates what is already in the transcript, so it is capped.
_GATHERED_REAPPEND_CAP = 6000


def _gathered_reappend(meta: AgentTurnMeta) -> str:
    """The gathered context as a self-contained block for forced-answer msgs."""
    ctx = meta.gathered_context.strip()
    if not ctx:
        return ""
    if len(ctx) > _GATHERED_REAPPEND_CAP:
        ctx = ctx[:_GATHERED_REAPPEND_CAP] + "\n…[gathered context truncated]"
    return ("\nThe information gathered so far, repeated here for your final "
            "answer (use it directly — do not rely on memory):\n"
            f"<gathered-context>\n{ctx}\n</gathered-context>")


def _agent_system_addendum(answer_instruction: str | None = None,
                           mention_attached_context: bool = True,
                           max_iterations: int | None = None,
                           max_tool_calls: int | None = None) -> str:
    from config.settings import RAG_AGENT_MAX_ITERATIONS, RAG_AGENT_MAX_TOOL_CALLS

    iters = max_iterations if max_iterations is not None else RAG_AGENT_MAX_ITERATIONS
    calls = max_tool_calls if max_tool_calls is not None else RAG_AGENT_MAX_TOOL_CALLS
    # The limits are SAID to the model, so they must be the limits this loop will
    # actually apply — a caller that overrides one here and not there tells the
    # model a rule the harness then breaks.
    return (
        tool_prompt_block(answer_instruction=answer_instruction,
                          mention_attached_context=mention_attached_context)
        + f"\n(Hard limits: at most {iters} tool turns and "
          f"{calls} tool calls total — then you MUST "
          "answer with the information you have.)"
    )


async def _decision_completion(
    complete: CompletionFn,
    messages: list[dict[str, Any]],
    model: str,
) -> str:
    """One non-thinking decision turn (fast, no reasoning leak)."""
    return await complete(list(messages), model, thinking=False)


async def run_agent_loop(
    *,
    complete: CompletionFn,
    # P14 §E: stays `str`. config.settings.DEFAULT_MODEL is `str | None`
    # (os.getenv("MODEL_NAME")), and three image-rewrite call sites used to pass it
    # through unguarded — which is not a fallback, it is None reaching the completion
    # callable. Each call site now says what it means (`DEFAULT_MODEL or ""`), and the
    # empty name is what bot_core.ai_client already answers with the explicit
    # "no model configured and DEFAULT_MODEL is not set" error. Widening this signature
    # instead would have moved the ambiguity into the loop, which has no use for it:
    # every one of its five uses needs a name to send.
    model: str,
    system_prompt: str = "",
    history_block: str = "",
    user_message: str = "",
    initial_context: str = "",
    initial_messages: list[dict[str, Any]] | None = None,
    answer_instruction: str | None = None,
    mention_attached_context: bool = True,
    budget_seconds: float | None = None,
    max_iterations: int | None = None,
    max_tool_calls: int | None = None,
) -> tuple[str, AgentTurnMeta]:
    """Run the bounded loop; ALWAYS returns ``(answer_text, meta)``.

    Give EITHER the individual parts (system_prompt/history_block/
    user_message/initial_context) OR ``initial_messages`` — a fully built
    message list (e.g. the fast path's budget-trimmed prompt), which is used
    verbatim with only the tool-protocol addendum appended to its system
    message.

    ``budget_seconds`` / ``max_iterations`` override the RAG defaults for THIS
    loop only. The image rewrite needs its own pair (§21): it is the one agent
    path whose turns are ANSWERS a reasoning model writes at
    `IMAGE_REASONING_EFFORT` (measured ~50 s median at medium), while the chat
    loop's 45 s was tuned for turns that only pick tools — sharing it made a
    live image rewrite hit the wall-clock fallback with nothing slow except the
    model's own thinking (probe 3, 2026-11-20).
    """
    from config.settings import (
        RAG_AGENT_BUDGET_SECONDS,
        RAG_AGENT_MAX_ITERATIONS,
        RAG_AGENT_MAX_TOOL_CALLS,
    )

    meta = AgentTurnMeta()
    # How many times the single-turn fallback has ALREADY been asked of the
    # backend (see the last-resort net at the end of the loop).
    fallback_attempts = 0
    iterations = (max_iterations if max_iterations is not None
                  else RAG_AGENT_MAX_ITERATIONS)
    calls_cap = (max_tool_calls if max_tool_calls is not None
                 else RAG_AGENT_MAX_TOOL_CALLS)
    addendum_args = dict(max_iterations=iterations, max_tool_calls=calls_cap)
    if initial_messages is not None:
        messages: list[dict[str, Any]] = [dict(m) for m in initial_messages]
        addendum = _agent_system_addendum(answer_instruction,
                                          mention_attached_context,
                                          **addendum_args)
        if messages and messages[0].get("role") == "system":
            base = str(messages[0].get("content") or "")
            messages[0]["content"] = (base + "\n\n" if base else "") + addendum
    else:
        messages = [
            {"role": "system",
             "content": system_prompt + "\n\n" + _agent_system_addendum(
                 answer_instruction, mention_attached_context, **addendum_args)},
        ]
        if history_block:
            messages.append({"role": "user", "content": history_block})
        first_user = user_message
        if initial_context:
            first_user = (f"<kb-context>\n{initial_context}\n</kb-context>\n\n"
                          f"{user_message}")
        messages.append({"role": "user", "content": first_user})

    deadline = time.monotonic() + (budget_seconds if budget_seconds is not None
                                   else RAG_AGENT_BUDGET_SECONDS)
    gathered: list[str] = [initial_context] if initial_context else []

    def _note_gathered(tool_line: str, result: str) -> None:
        gathered.append(f"{tool_line}\n{result}")
        meta.gathered_context = "\n\n".join(g for g in gathered if g)

    async def _finish_with_fallback(reason: str) -> tuple[str, AgentTurnMeta]:
        """Single-turn answer over the tool transcript (results included)."""
        nonlocal meta, fallback_attempts
        fallback_attempts += 1
        log.info("agent fallback (%s): single-turn answer over %d messages",
                 reason, len(messages))
        meta.fallback = True
        meta.fallback_reason = reason
        fb_messages = list(messages) + [{
            "role": "user",
            "content": (f"(The tool loop ended early: {reason}.) Give your "
                        "final answer now in plain text, using the "
                        "information above. Cite file/section per key claim; "
                        "if nothing relevant was found, say plainly that it "
                        "is not in the rules/campaign notes."
                        + _gathered_reappend(meta)),
        }]
        try:
            text = await complete(fb_messages, model, thinking=True)
        except Exception as exc:  # noqa: BLE001 — even the fallback died
            raise RuntimeError(
                f"agent fallback completion failed: {exc}") from exc
        return await _plain_final(text, fb_messages, complete, model), meta

    async def _plain_final(
        text: str,
        messages: list[dict[str, Any]],
        complete: CompletionFn,
        model: str,
    ) -> str:
        """A forced/final answer must be PROSE. If the model emits a tool
        call (or a mangled tool-call fragment) instead — there is no budget
        left to execute it — nudge once for plain text; if that still yields
        one, strip the JSON and return whatever prose remains."""
        text = text.strip()
        if not _is_tool_call(text) and not looks_like_tool_call_fragment(text):
            return text
        log.warning("final answer was a tool call; nudging once for plain text")
        nudged = list(messages) + [
            {"role": "assistant", "content": text},
            {"role": "user",
             "content": ("No more tool calls — the budget is spent. Answer in "
                         "PLAIN TEXT now, using the information above."
                         + _gathered_reappend(meta))},
        ]
        try:
            retry = (await complete(nudged, model, thinking=True)).strip()
            if not _is_tool_call(retry):
                return retry
            text = retry
        except Exception as exc:  # noqa: BLE001 — keep the stripped original
            # The retry was prose after all, or the parse blew up. Either way we
            # fall back to stripping what we have — but say which one, so the two
            # are not one silent line in the logs.
            log.debug("agent loop: retry parse fell back to the original text: %r", exc)
        prose = _strip_tool_json(text)
        return prose or ("I couldn't finish that lookup within the tool "
                         "budget; please try asking again.")

    try:
        for iteration in range(1, iterations + 1):
            meta.iterations = iteration
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return await _finish_with_fallback("wall-clock budget exceeded")

            try:
                turn_text = await asyncio.wait_for(
                    _decision_completion(complete, messages, model),
                    timeout=max(1.0, remaining),
                )
            except (asyncio.TimeoutError, TimeoutError):
                return await _finish_with_fallback("decision turn timed out")
            except Exception as exc:  # noqa: BLE001 — backend failure → fallback
                log.warning("agent decision turn failed (%s)", exc)
                return await _finish_with_fallback(f"decision turn error: {exc}")

            # ── Parse: tool call(s), or a plain-text answer ─────────────
            try:
                calls = parse_tool_calls(turn_text)
            except ToolCallParseError:
                calls = None  # invalid JSON present — same handling as none
            if not calls:
                t = turn_text.strip()
                # A mangled tool-call fragment is NOT an answer even when it
                # clears the length gate (observed live: `< tool_call>{…}` got
                # painted verbatim as an image prompt, 2026-10-28).
                if len(t) >= _MIN_ANSWER_CHARS and \
                        not looks_like_tool_call_fragment(turn_text):
                    return t, meta  # plain-text answer
                # Too short / malformed call fragment — nudge.
                messages.append({"role": "assistant", "content": turn_text})
                messages.append({
                    "role": "user",
                    "content": ("That was neither a valid tool call nor an "
                                "answer. Reply with exactly one JSON object "
                                '{"tool": "<name>", "args": {...}} (or an '
                                "array of them) or answer in plain text."),
                })
                continue

            # ── Valid tool call(s) → execute (global cap) ───────────────
            messages.append({"role": "assistant", "content": turn_text})
            remaining_calls = calls_cap - len(meta.tool_calls)
            if remaining_calls <= 0:
                messages.append({
                    "role": "user",
                    "content": ("Tool-call limit reached — answer now in "
                                "plain text with the information gathered so "
                                "far."),
                })
                continue
            batch = calls[:remaining_calls]
            skipped = len(calls) - len(batch)

            # A repeated identical call is almost always the model forgetting
            # it already has the answer — and the repeat costs a FULL model
            # turn (measured: a 145 s rewrite that re-read the same section
            # three times, while the tools themselves took 4 s). Refuse the
            # duplicate instead of running it: the message costs nothing and
            # sends the model on to what it actually needs.
            seen = meta.seen_calls
            fresh: list[tuple[str, dict[str, Any]]] = []
            dupes: list[tuple[str, dict[str, Any]]] = []
            for cname, cargs in batch:
                key = (cname, json.dumps(cargs, sort_keys=True,
                                         ensure_ascii=False))
                (dupes if key in seen else fresh).append((cname, cargs))
            for cname, cargs in dupes:
                meta.tool_calls.append(cname)
                meta.tool_calls_detail.append({
                    "tool": cname, "args": cargs, "result_chars": 0,
                    "tool_error": False, "duplicate": True,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": f"call_{len(meta.tool_calls)}",
                    "content": ("You already made this exact call and its "
                                "result is above — use it. Search for "
                                "something else, or answer."),
                })
            batch = fresh

            # Independent, read-only tools — run the WHOLE BATCH in parallel
            # (wall clock ≈ slowest call, not the sum). Every failure is
            # data for the model, never fatal.
            async def _run_one(
                pair: tuple[str, dict[str, Any]],
            ) -> ToolResult:
                cname, cargs = pair
                try:
                    return await execute_tool(cname, cargs)
                except ToolCallParseError as exc:
                    return ToolResult(f"Tool error: {exc}")
                except Exception as exc:  # noqa: BLE001 — tool failure is data
                    log.warning("agent tool %s failed: %s", cname, exc)
                    return ToolResult(f"Tool error: {type(exc).__name__}: {exc}")

            results = await asyncio.gather(*(_run_one(c) for c in batch))
            for (cname, cargs), result in zip(batch, results):
                seen.add((cname, json.dumps(cargs, sort_keys=True,
                                           ensure_ascii=False)))
                text = result.text
                meta.evidence.extend(result.evidence or [])
                # One number for one budget (P7 §E): the tool layer guarantees
                # TOOL_RESULT_CAP, so this slice is a belt, not a second cap.
                # The turn log records the length the MODEL received — the old
                # pair (30 370 recorded / 4 000 delivered) made a truncated read
                # look complete in every log written afterwards.
                content = text[:TOOL_RESULT_CAP]
                detail: dict[str, Any] = {
                    "tool": cname,
                    "args": cargs,
                    "result_chars": len(content),
                    "tool_error": text.startswith("Tool error:"),
                }
                if len(text) != len(content):
                    # A tool that overshot its own cap: name it instead of
                    # hiding the difference in a silent slice.
                    detail["result_chars_from_tool"] = len(text)
                meta.tool_calls.append(cname)
                meta.tool_calls_detail.append(detail)
                _note_gathered(
                    f"[{cname} {json.dumps(cargs, ensure_ascii=False)}]",
                    content)
                messages.append({
                    "role": "tool",
                    "tool_call_id": f"call_{len(meta.tool_calls)}",
                    "content": content,
                })
            if skipped > 0:
                messages.append({
                    "role": "user",
                    "content": (f"{skipped} more call(s) were not executed — "
                                "the tool-call limit was reached. Answer now "
                                "in plain text with what you have."),
                })

        # Iteration cap reached — force the final answer.
        messages.append({
            "role": "user",
            "content": ("Iteration limit reached — give your final answer "
                        "now in plain text with the information gathered."
                        + _gathered_reappend(meta)),
        })
        forced = await complete(messages, model, thinking=True)
        return await _plain_final(forced, messages, complete, model), meta
    except Exception as exc:  # noqa: BLE001 — last-resort safety net
        log.warning("agent loop failed (%s); falling back", exc)
        if fallback_attempts:
            # The fallback completion ALREADY ran and already failed. Asking
            # again spends a second full completion on a backend that just
            # refused us: pre-P4, a decision turn that raised and a fallback
            # that raised produced THREE completions for one turn (decision +
            # fallback + fallback-of-the-fallback), each with its own idle
            # timeout to burn before the user saw anything. The static message
            # is what the inner handler returns anyway — get there without the
            # extra request.
            log.warning(
                "agent fallback already failed (%d attempt(s)); not asking the "
                "backend again", fallback_attempts)
            meta.fallback = True
            meta.fallback_reason = str(exc)
            return ("The knowledge-base lookup hit an unexpected error; "
                    "please try again."), meta
        try:
            return await _finish_with_fallback(f"loop error: {exc}")
        except Exception:  # noqa: BLE001
            meta.fallback = True
            meta.fallback_reason = str(exc)
            return ("The knowledge-base lookup hit an unexpected error; "
                    "please try again."), meta
