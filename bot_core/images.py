"""The image PROMPT pipeline (#42/#84) — request in, paintable prompt out.

This module decides WHAT gets painted: the user's request goes through the chat
model, the `<image_plan>` contract, the composer in bot_core.image_prompt, and
the older prose fallback; the party dossier, the Visual Anchors and the campaign
profile are loaded here; a lookup that arrives mid-painting queues here.

Everything that touches the CARD that paints the prompt lives in
:mod:`bot_core.image_backend` — the Studio management API (status / load /
unload), the gpu-switch helper (rag ⇄ image on the 4070), the exclusive
generation window and its IMAGE_MODE_HOLD_S hold, the ``images.generate``
call, and the two entry points :func:`generate_image` / :func:`generate_images`
(re-exported here, because callers of this module have always had them).

Two ordering rules that are measurement-governed, not style (see AGENTS.md and
docs/internal/IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md):
- **Prompt rewriting always runs FIRST, while rag mode is live** — the rewrite's
  KB tools include the reranker, which a mode switch takes offline.
- …**but a rewrite is not locked to a painting window**: a correction pass whose
  fix is reading the vault queues behind the card (:class:`_LookupWindow`), and
  findings the model fixes from its own words never wait.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict
from pathlib import Path

from types import TracebackType
from typing import Any, Callable, Sequence

from openai import AsyncOpenAI
from openai import OpenAIError as OpenAIError  # re-exported: bot_core.session_images
# catches it around generate_images, which re-exports it from bot_core.images

# image_backend is the 4070 face: Studio HTTP + the gpu-switch helper.
from bot_core import agent_loop, image_backend, image_prompt, image_records, prompt_profile
from bot_core.agent_loop import CompletionFn, looks_like_tool_call_fragment, run_agent_loop
from bot_core.ai_client import _create_with_reasoning_fallback
from bot_core.errors import extract_reply_text
# `ImageGenError as ImageGenError` is the explicit-re-export form mypy accepts
# (P14 §E): bot_core.session_images and commands/generate_image_command import it from
# THIS module, and a bare import is an implicit re-export mypy refuses to vouch for.
from bot_core.image_backend import ImageGenError as ImageGenError
from bot_core.image_backend import (
    generate_image as generate_image,
    generate_images as generate_images,
    image_gen_configured as image_gen_configured,
)
from config.settings import (
    DEFAULT_MODEL,
    IMAGE_CODE_CORRECTIONS,
    IMAGE_MAX_SIZE,
    IMAGE_REASONING_EFFORT,
    IMAGE_REWRITE_AGENT_BUDGET_SECONDS,
    IMAGE_REWRITE_LOOKUP_WAIT_S,
    IMAGE_REWRITE_MAX_TOKENS,
    INFER_API_KEY,
    INFER_URL,
    KB_PATH,
)

log = logging.getLogger("bot.bot_core.images")






# ── Prompt rewriting (chat model — MUST run BEFORE the mode switch) ───────
# ── Rewrite policy (layered: repo file + vault character rules) ────────────
# The prompt-engineering policy is NOT hardcoded here — it lives in two
# editable places so rule changes never need a code edit:
#   1. prompts/image_rewrite_system.md (repo, ships in the image) — world,
#      style, template, budgets, generic rules.
#   2. the vault note HumbleWood/Image Generation Policy.md —
#      CHARACTER-specific rules (googly eyes, species hotfixes, pronouns),
#      editable directly in Obsidian; fills the {{CHARACTER_RULES}} slot.
# Both are re-read on EVERY rewrite call, so edits apply to the next image
# without a restart. Missing files degrade to safe built-ins (logged).

_POLICY_FILE = Path(__file__).resolve().parent.parent / "prompts" \
    / "image_rewrite_system.md"
_CHAR_RULES_FILE = Path(KB_PATH) / "humblewood" / "HumbleWood" \
    / "Image Generation Policy.md"


def char_rules_path() -> Path:
    """Where the vault's *Image Generation Policy* note is read from, right now.

    Public because the test suite and the offline rehearsal have to ask "is this
    measurement against the real vault possible?" instead of reaching into a
    private constant. Reads the module attribute, so a test that points the note
    somewhere else is seen here too.

    Open finding (reported in docs/internal/quality/P12_tests.md §J, not fixed
    here): the PATH is this campaign's. The party sheet's path comes from the
    Campaign Prompt Profile; this one is hardcoded, which is the one piece of
    campaign data still living in this module. Moving it to a `policy_note:`
    profile field is a data-contract change inside a behaviour-frozen pipeline,
    so it needs the table owner's call rather than a silent one.
    """
    return _CHAR_RULES_FILE

# Safety net ONLY — the vault note is the source of truth for character rules
# (per-character facts live on the sheets themselves; only cross-cutting rules
# belong in the note, and its googly-eyes rule is mirrored here).
_DEFAULT_CHARACTER_RULES = (
    "(the vault's character-rules note is missing — follow the request, the party "
    "dossier and the campaign profile, and invent nothing about a named character)"
)

# Last-resort policy if the repo file is missing from the image entirely. Like every
# other fallback here it carries no campaign prose: the opening style sentence comes
# from the Campaign Prompt Profile, through {{OPENING_STYLE}}.
_FALLBACK_POLICY = (
    "You are a prompt engineer for an image model. Rewrite the user's request into "
    "ONE rich prompt: [STYLE] open with this sentence VERBATIM: {{OPENING_STYLE}}; "
    "[SCENE] setting/action in at most 45 words, closing with 'Exactly N named "
    "figures in this image.'; [CHARACTERS] one line per character, each character's "
    "Visual Anchor reused verbatim when their sheet has one; [LIGHTING] at most "
    "15 words. No negations in the prompt; include user-requested text VERBATIM.\n"
    "Character rules: {{CHARACTER_RULES}}\n"
    "Party dossier: {{PARTY_DOSSIER}}\n"
    "Ground campaign specifics with the knowledge-base tools before writing."
)

# The party sheet is a THIRD editable layer: the party itself (names, species,
# pronouns, Visual Anchors) is read straight from the vault on every rewrite,
# so a group request no longer depends on the model successfully retrieving it.
# Until this existed (2026-11-18) group rewrites were pure retrieval gambles:
# when the sheet lookup failed the model invented party members outright —
# "die ganze Gruppe" produced a badger named Bramble and an antlered elf named
# Elara, Colum as a raven and Trixy as a tabby cat, and dropped Seta, Bubo and
# Romi entirely.
# Which sheet holds the Visual Anchors, and which style sentence every prompt
# opens with, are no longer Python constants: they are lines in
# <KB_PATH>/Campaign Prompt Profile.md (docs/campaign-profile.md), so a second
# campaign setting is a second profile file and not a code change.
def _party_sheet_file() -> Path | None:
    return prompt_profile.party_sheet_path()


def _base_style() -> str:
    """The style sentence the policy makes the model open with VERBATIM.

    Also the structural check that a rewrite is a PROMPT and not narration. An
    empty profile line means the campaign has no fixed opening, and then there is
    nothing to check — see `_looks_like_prompt`.
    """
    return prompt_profile.load().style

_MAX_ANCHOR_CHARS = 900   # a Visual Anchor runs ~550; a runaway quote must not
# monopolise the system prompt (it is truncated with a warning instead)

_NO_DOSSIER = ("(No party dossier available — look the campaign characters up "
               "with the knowledge-base tools.)")


def _parse_party_sheet(raw: str) -> list[tuple[str, str, str]]:
    """(name, species/pronoun line, Visual Anchor) per character block.

    Sheet shape (the convention the sheets follow):
      `# Name` → a free line (species, class, pronouns) → portraits →
      `## Appearance` → `## Visual Anchor …` with the anchor as a `>` quote.
    Characters without an anchor are skipped: without one there is nothing to
    inject, and the model's own no-anchor creature rules apply to them.
    """
    out: list[tuple[str, str, str]] = []
    name = desc = anchor = ""
    expect_anchor = False
    in_fence = False

    def flush() -> None:
        if name and anchor:
            out.append((name, desc, anchor))

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue    # a '# ' inside a stat block is not a character heading
        if s.startswith("# "):
            flush()
            name, desc, anchor, expect_anchor = s[2:].strip(), "", "", False
        elif name and not desc and s and not s.startswith(("#", ">", "!", "[")):
            desc = s
        elif s.startswith("## "):
            expect_anchor = "visual anchor" in s.lower()
        elif expect_anchor and s.startswith("> "):
            anchor = s[2:].strip()
            expect_anchor = False
    flush()
    return out


def _load_party_dossier() -> str:
    """The party roster + every Visual Anchor, re-read on EVERY rewrite."""
    sheet = _party_sheet_file()
    if sheet is None:
        return ""
    try:
        raw = sheet.read_text(encoding="utf-8")
    except OSError as exc:
        log.warning("party sheet unreadable (%s) — no party dossier injected", exc)
        return ""
    entries = _parse_party_sheet(raw)
    if not entries:
        log.warning("party sheet has no parsable 'Visual Anchor' quote — "
                    "no party dossier injected")
        return ""
    lines = [
        "The player characters, read from the vault right now. Each Visual Anchor",
        "is given in FULL: when that character is in the image, copy their anchor",
        "VERBATIM from here — do not rephrase it, do not shorten it, and do not use",
        "a tool call to look it up. Anyone not listed is NOT a party member.",
        "",
        "Everything ELSE the request names (an NPC, a merchant, a bandit, a",
        "monster, a place, an item) has no entry here and MUST be looked up in the",
        "knowledge base BEFORE you write it: the session logs carry 'Lexikon:",
        "Personen' rosters that name recurring NPCs and describe them, and",
        "monsters come from the rules. NEVER invent an appearance for a named NPC.",
        "Batch it: emit every lookup you",
        "need as ONE array of tool calls in a SINGLE decision turn — the loop only",
        "has a few turns, so one search per turn runs out of budget.",
    ]
    for name, desc, anchor in entries:
        a = anchor
        if len(a) > _MAX_ANCHOR_CHARS:
            a = a[:_MAX_ANCHOR_CHARS].rsplit(" ", 1)[0] + "…"
            log.warning("Visual Anchor of %s exceeds %d chars — truncated in the "
                        "dossier", name, _MAX_ANCHOR_CHARS)
        lines.append(f"- {name}" + (f" — {desc}" if desc else "")
                     + f"\n  Visual Anchor: {a}")
    return "\n".join(lines)


def _norm_prompt(text: str) -> str:
    """Compare prompts past the model's punctuation habits.

    Live outputs carry stray spaces ('storybook charm . Seta stands…'), so the
    check compares letters/digits only.
    """
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def looks_like_image_prompt(text: str) -> bool:
    """False for narration: the policy makes a real prompt OPEN with the base
    style sentence, so its absence means the model answered with something
    else — a plan, a comment, an apology. Observed live 2026-11-18: a group
    request returned "I need to look up the Player Characters sheet…" and that
    text would otherwise have been PAINTED.

    A paraphrased-but-real prompt still passes on the distinctive opening
    phrase, so the guard rejects narration rather than wording drift.
    """
    n = _norm_prompt(text)
    if not n:
        return False
    style = _norm_prompt(_base_style())
    if not style:
        # No style sentence configured for this campaign, so there is no opening
        # phrase to key on. Rejecting everything would turn a profile without a
        # style line into a bot that never paints.
        return True
    if n.startswith(style):
        return True
    head = _norm_prompt(_base_style().split(" — ")[0])
    return bool(head) and head in n[:220]


# One corrective retry: cheap (the narration cases answered in ~3 s with no
# tool calls) and it recovers the reply instead of dropping to the raw request.
_RETRY_NUDGE = (
    "Your previous answer was not an image prompt — it was a plan or a comment. "
    "The party and their Visual Anchors are already in your system prompt, so no "
    "lookup is needed. Write the final prompt NOW: open with the base style "
    "sentence VERBATIM, then scene, then one line per character, then lighting. "
    "Reply with the prompt only.\n\nRequest: "
)


def _load_rewrite_system() -> str:
    """Assemble the rewrite system prompt (repo policy + vault char rules)."""
    try:
        raw = _POLICY_FILE.read_text(encoding="utf-8")
        # The file starts with a human-facing header (how the layering works);
        # only the policy sections themselves belong in the system prompt.
        policy = raw.split("## World", 1)[1] if "## World" in raw else raw
    except OSError as exc:
        log.error("rewrite policy file missing (%s) — using built-in fallback",
                  exc)
        policy = _FALLBACK_POLICY
    try:
        char_rules = _strip_editor_preamble(
            _CHAR_RULES_FILE.read_text(encoding="utf-8"))
        if not char_rules:
            raise OSError("empty")
    except OSError as exc:
        log.warning("character-rules vault note missing (%s) — using built-in "
                    "default", exc)
        char_rules = _DEFAULT_CHARACTER_RULES
    return (policy
            .replace("{{OPENING_STYLE}}", _opening_style())
            .replace("{{CHARACTER_RULES}}", char_rules)
            .replace("{{PARTY_DOSSIER}}", _load_party_dossier() or _NO_DOSSIER)
            .strip())


def _opening_style() -> str:
    """Style sentence + the campaign's own sentence about its beings.

    The same opening the composer writes (`compose_prompt` prepends
    `base_style` then `world_rule`), so the prose fallback and the plan path open a
    prompt identically — and neither has campaign wording baked into the repo.
    """
    profile = prompt_profile.load()
    style = (profile.style or "").rstrip(". ")
    rule = (profile.world_rule or "").rstrip(". ")
    if style and rule:
        return f"{style}. {rule}"
    return style or rule






def _chat_client() -> AsyncOpenAI:
    """OpenAI client for the CHAT backend (prompt rewriting; INFER_URL)."""
    return AsyncOpenAI(api_key=INFER_API_KEY, base_url=INFER_URL, max_retries=0)


def _make_completer(client: AsyncOpenAI) -> CompletionFn:
    """The completion callable the agent loop drives (shared by both rewrite
    paths — the plan path and the older prose path)."""

    async def _complete(
        messages: list[dict[str, Any]], model: str, *, thinking: bool,
    ) -> str:
        # The loop's `thinking` flag used to gate the effort here, and that made
        # the setting inert: measured live, a plan answer arrives out of a
        # DECISION turn (thinking=False), so a whole rewrite ran reasoning-off
        # and the configured level never reached a single request. The effort is
        # now applied to every rewrite turn — decision, answer, lookup and
        # fallback alike — which is what the §12 measurement actually varied.
        # Same param plumbing + 4xx fallback as the main AI path
        # (bot_core.ai_client, #20).
        resp = await asyncio.wait_for(
            _create_with_reasoning_fallback(
                client,
                IMAGE_REASONING_EFFORT,
                model=model,
                messages=list(messages),
                # IMAGE_REWRITE_MAX_TOKENS grows with the reasoning effort: a
                # plan is short (~600 chars) but the loop's forced-answer turn
                # repeats the gathered context, the older prose path writes
                # ~2000-char prompts, and any of those can be eaten by the
                # thinking budget (observed live: a party prompt died at 671
                # chars at a 2048 cap).
                max_tokens=IMAGE_REWRITE_MAX_TOKENS,
            ),
            timeout=120.0,
        )
        return extract_reply_text(resp, default="").strip()

    return _complete


# ── The per-request record (pipeline v2, step 2) ────────────────────────────
# Two lines per request, same id: "rewrite" (what the model decided and the renderer
# produced) and "paint" (filled by image_backend after the card window). The record is
# how a finding, a cut or a regression is inspected later without re-running anything,
# and it is what scripts/image_replay.py re-renders the recorded PLAN from.

_RECORD_REPLY_MAX = 20_000      # a full plan reply is ~1-2k; a runaway one is not worth it
_RECORD_CONTEXT_MAX = 20_000    # the raw tool transcript, until evidence is structured


def _record_turn(rec: image_records.ImageRecord, out: str,
                 meta: agent_loop.AgentTurnMeta) -> None:
    rec.turns.append({
        "reply": (out or "")[:_RECORD_REPLY_MAX],
        "tool_calls": list(meta.tool_calls),
        "tool_calls_detail": meta.tool_calls_detail,
        "fallback": meta.fallback,
        "fallback_reason": meta.fallback_reason,
        "iterations": meta.iterations,
    })
    gathered = meta.gathered_context or ""
    if gathered:
        joined = (rec.gathered_context + "\n\n" + gathered).strip()
        rec.gathered_context = joined[:_RECORD_CONTEXT_MAX]


def _record_composed(rec: image_records.ImageRecord,
                     composed: image_prompt.Composed,
                     plan: image_prompt.ImagePlan | None,
                     *, refined: bool = False) -> None:
    """Fill what the RENDERER produced. The last call is the prompt that gets painted."""
    if plan is not None:
        payload = image_records._jsonable(plan)
        if refined:
            rec.refined_plan = payload
            rec.refined = True
        else:
            rec.plan = payload
    rec.prompt = composed.prompt
    rec.figures = composed.figures
    rec.foreground = composed.foreground
    rec.block_chars = tuple(composed.block_chars)
    rec.findings = [image_records._jsonable(f) for f in composed.findings]
    rec.cuts = list(composed.cuts)
    rec.warnings = list(composed.warnings)
    rec.ungrounded = list(composed.ungrounded)
    rec.invented = list(composed.invented)


# ── The plan path (#84): the model plans, the composer writes the prompt ──

_PLAN_FILE = Path(__file__).resolve().parent.parent / "prompts" \
    / "image_plan_system.md"

_NO_ROSTER = ("(No party roster available — look EVERY character up with the "
              "knowledge-base tools and give each one a `look` and a `source`.)")

# One corrective retry, same reasoning as _RETRY_NUDGE below: the failure cases
# answered in ~3 s with no tool calls, so a retry is cheap and recovers the
# answer instead of dropping to the raw request.
_LOOKUP_NUDGE = (
    "These named characters are not in the party sheet, and you have not "
    "retrieved their appearance from the vault: {{NAMES}}.\n"
    "Search the vault for each one NOW — one search per character, all in a "
    "single batch — and open the section that names them if a search found "
    "one. Then output the WHOLE plan again (scene sentence, every figure, the "
    "count) with their `look` written from what you retrieved and `source` "
    "citing the exact \"file\" value it came from. If the vault holds no "
    "appearance for one, leave its `look` out and name it in the scene "
    "instead: an appearance you made up is worse than none.")

_PLAN_RETRY_NUDGE = (
    "Your previous answer had no <image_plan> block, so nothing could be "
    "painted. The party roster and its appearance fields are ALREADY in your "
    "system prompt — no lookup is needed for them. Answer NOW with the "
    "<image_plan> block alone: scene (naming individuals, never a crowd noun), "
    "figures (name + pose, plus `look`/`source` for anyone off the roster), "
    "entities, lighting, palette, mood.\n\nRequest: "
)

# How the answer must look, said by CODE. The shared chat-path addendum used to
# be appended verbatim here and it ended "answer in plain text (no JSON)" —
# measured sitting directly under a contract that demands a JSON block (analysis
# §15), which is the shape of the narration-instead-of-plan failures
# _PLAN_RETRY_NUDGE exists to mop up.
_IMAGE_ANSWER_INSTRUCTION = (
    "Answering: your final answer must be the <image_plan> block of the "
    "contract and nothing else — not prose, not lookup findings, not the image "
    "described in sentences. A reply without that block cannot be painted and is "
    "discarded. On a lookup turn, reply only with the JSON tool call.")


def _strip_editor_preamble(text: str) -> str:
    """Drop the vault note's header, which is written for the human editing it.

    Image Generation Policy.md opens with 610 characters addressed to the vault's
    owner — 'This note is loaded into the system prompt… Edit freely — changes
    apply to the next image… Write direct instructions for the model; keep it
    short.' The prose path already skipped its file's header; the plan path was
    injecting this one whole, telling the model to edit a markdown file.
    """
    i = text.find("\n## ")
    return text[i + 1:].strip() if i >= 0 else text.strip()


def _wrap_request(text: str) -> str:
    """The request as a labelled block, the way ASK_AI sends its context blocks.

    A bare sentence under ~13k characters of rules is how a request gets
    paraphrased instead of answered; ASK_AI gained the same benefit from tagging
    its context ("<history_context> … do NOT re-answer these").
    """
    return f"<request>\n{text}\n</request>"


# What the LAST image in this channel was. A follow-up ("nochmal mit Fackeln",
# "ohne die Banditen") is an edit of a frame, but the rewrite was amnesiac: it
# re-planned from scratch and re-searched the same NPCs. In-memory and bounded —
# a restart forgets, which is the right failure mode for a stale frame.
_PLAN_MEMORY: "OrderedDict[Any, str]" = OrderedDict()
_PLAN_MEMORY_MAX = 12
_PREVIOUS_PLAN_MAX_CHARS = 700


def _plan_note(plan: image_prompt.ImagePlan) -> str:
    """A plan rendered small enough to be worth re-reading every later turn."""
    parts = [f"scene: {plan.scene}"]
    for f in plan.figures:
        pose = str(getattr(f, "pose", "") or "").strip()
        parts.append(f"- {f.name}" + (f": {pose}" if pose else ""))
    if plan.entities:
        parts.append("entities: " + ", ".join(plan.entities))
    for label, value in (("lighting", plan.lighting), ("palette", plan.palette),
                         ("mood", plan.mood)):
        if value:
            parts.append(f"{label}: {value}")
    note = "\n".join(parts)
    return note if len(note) <= _PREVIOUS_PLAN_MAX_CHARS \
        else note[:_PREVIOUS_PLAN_MAX_CHARS].rstrip() + " …"


def _remember_plan(key: Any, plan: image_prompt.ImagePlan) -> None:
    if key is None:
        return
    _PLAN_MEMORY[key] = _plan_note(plan)
    _PLAN_MEMORY.move_to_end(key)
    while len(_PLAN_MEMORY) > _PLAN_MEMORY_MAX:
        _PLAN_MEMORY.popitem(last=False)


def _previous_plan_block(key: Any) -> str:
    note = _PLAN_MEMORY.get(key) if key is not None else None
    if not note:
        return ""
    return ("<previous_image_plan>\n"
            "The plan of the LAST image painted in this channel. The new request "
            "may be an edit of it (\"again, but with torches\", \"without the "
            "bandits\"): keep what still applies and re-use the same characters. "
            "If the new request is unrelated, ignore this block entirely.\n"
            f"{note}\n</previous_image_plan>")


def _load_anchors() -> dict[str, image_prompt.Anchor]:
    """Party anchors, re-read from the vault on EVERY rewrite.

    Re-reading is deliberate: a Visual Anchor the user edits in Obsidian must
    take effect on the next image, not the next bot restart.
    """
    sheet = _party_sheet_file()
    if sheet is None:
        return {}
    try:
        raw = sheet.read_text(encoding="utf-8")
    except OSError as exc:
        log.warning("party sheet unreadable (%s) — no anchors for the composer", exc)
        return {}
    anchors = {a.name: a for a in image_prompt.parse_party_sheet(raw)}
    untyped = [a.name for a in anchors.values() if not a.typed]
    if untyped:
        log.info("party anchors still in the legacy single-paragraph form for: %s "
                 "(painted verbatim; field overrides fall back to clause "
                 "filtering)", ", ".join(untyped))
    return anchors


def _load_roster_block() -> str:
    """The roster as the plan path needs it: names + a PREVIEW of each field.

    The model must know which field a request is asking to change ("her cloak" →
    `outfit`), but it no longer copies these values — the composer paints them in
    full. A 110-character preview per field is enough to aim an override and keeps
    the system prompt small: the rewrite path used to inject 12,564 characters, of
    which the model had to reproduce 2,757.
    """
    anchors = _load_anchors()
    if not anchors:
        return _NO_ROSTER
    lines = [f"fields you may override: {', '.join(image_prompt.ANCHOR_FIELDS)} "
             "(outfit = clothing, signature = carried/built-in items)", ""]
    for a in anchors.values():
        # "Pronouns: she/her" is not something an image can paint, and it cost 6 x 18
        # characters of the rewrite's system prompt while the model was deciding how
        # to draw the cast. It stays in the sheet, where the chat path reads it.
        desc = re.sub(r"\s*Pronouns:\s*[^.)]*[.)]?\s*", " ", a.desc).strip(" ;")
        lines.append(f"- {a.name}" + (f" — {desc}" if desc else ""))
        if a.typed:
            for f in image_prompt.ANCHOR_FIELDS:
                v = a.fields.get(f, "")
                if not v:
                    continue
                preview = v if len(v) <= 110 else v[:110].rsplit(" ", 1)[0] + "…"
                lines.append(f"    {f}: {preview}")
        else:
            preview = a.blob if len(a.blob) <= 200 else a.blob[:200] + "…"
            lines.append(f"    appearance (one block, painted verbatim; an "
                         f"override replaces the whole look): {preview}")
        for x in a.extra:
            lines.append(f"    extra: {x}")
    return "\n".join(lines)


def _load_plan_system() -> str:
    """Assemble the plan-contract system prompt (repo contract + vault layers)."""
    try:
        raw = _PLAN_FILE.read_text(encoding="utf-8")
    except OSError as exc:
        raise ImageGenError(f"plan contract file missing ({exc})") from exc
    try:
        char_rules = _strip_editor_preamble(
            _CHAR_RULES_FILE.read_text(encoding="utf-8"))
        if not char_rules:
            raise OSError("empty")
    except OSError as exc:
        log.warning("character-rules vault note missing (%s) — using built-in "
                    "default", exc)
        char_rules = _DEFAULT_CHARACTER_RULES
    return (raw.replace("{{CHARACTER_RULES}}", char_rules)
             .replace("{{PARTY_ROSTER}}", _load_roster_block())
             .strip())


_READ_ARG_KEYS = ("path", "paths", "relPath", "relPaths", "file", "files",
                  "folder", "dir")
_FILE_IN_RESULTS = re.compile(r'"(?:file|relPath|path)"\s*:\s*"([^"]+\.(?:md|txt))"')


def _read_paths_from(detail: list[dict[str, Any]]) -> list[str]:
    """Files this rewrite OPENED (kb_read_section and friends).

    `read_section` is called with a folder name rather than a vault path, which
    is why `source_matches` compares path segments instead of whole strings.
    """
    out: list[str] = []
    for d in detail or []:
        args = d.get("args")
        if not isinstance(args, dict):
            continue
        for key in _READ_ARG_KEYS:
            v = args.get(key)
            if isinstance(v, str) and v.strip():
                out.append(v)
            elif isinstance(v, (list, tuple)):
                out.extend(x for x in v if isinstance(x, str) and x.strip())
    return out


def _snippet_paths_from(gathered: str, opened: Sequence[str]) -> list[str]:
    """Files that came back as search HITS — seen, but only as a snippet.

    Every kb_search hit carries its file, so a description taken from a hit is
    grounded in the vault; what it is not is fully read. The composer accepts
    such a `look` only when its wording is traceable to the retrieved text
    (image_prompt.verify_look), which is the difference between reading a note
    and pattern-matching a headline.
    """
    opened_last = {o.strip().rstrip("/").rsplit("/", 1)[-1].lower()
                   for o in opened if o.strip()}
    out: list[str] = []
    for hit in _FILE_IN_RESULTS.findall(gathered or ""):
        last = hit.rsplit("/", 1)[-1].lower()
        if any(last == o or last in o or o in last for o in opened_last):
            continue                      # counted as a read already
        out.append(hit)
    return out


_CALL_ECHO = re.compile(
    r"^\[(search_kb|find_in_kb|read_section|read_file|list_files|update_kb|"
    r"delete_kb|kb_stats|kb_permissions)\s+\{")

#: A tool-call echo line, and the file it asked to open (for read_section).
_CALL_FILE = re.compile(r'''\[\w+\s+\{.*?"file"\s*:\s*"([^"]+)"''', re.DOTALL)


def _vault_evidence(gathered: str) -> str:
    """The material the loop READ, without the questions it asked.

    The agent's gathered context records each call as `[search_kb {"query": …}]`
    followed by the hits. The query line is the model's own words, and the species
    gate reads evidence as a statement about the campaign — so a model that searched
    "Frey species beast-folk badger rat lizard" had, a second later, "vault
    evidence" that Boss Frey is a lizard. Round 8 of the evaluation run (§17) caught
    exactly that: the retag fired on a string no campaign file contains.
    """
    kept: list[str] = []
    skip_read = False
    for line in (gathered or "").splitlines():
        st = line.strip()
        if _CALL_ECHO.match(st):
            # Reading the party sheet is not evidence about anybody else in the
            # frame: the whole line after it is a player character's own species.
            hit = _CALL_FILE.search(st)
            skip_read = bool(hit and _is_sheet(hit.group(1)))
            continue
        if skip_read:
            continue
        if '"file"' in st and "hit" in st:
            trimmed = _drop_sheet_hits(st)
            if trimmed:
                kept.append(trimmed)
            continue
        kept.append(line)
    return "\n".join(kept)


def _is_sheet(path: str) -> bool:
    """Is this the party roster sheet (the one whose species lines are OURS)?"""
    sheet = _party_sheet_file()
    if not sheet or not path:
        return False
    tail = sheet.name.lower()
    return path.rstrip("/").rsplit("/", 1)[-1].lower() == tail


def _drop_sheet_hits(line: str) -> str:
    """Rebuild a search-hit line without the party sheet among its hits.

    A hit list is JSON, so this is parsing, not interpretation. When it cannot be
    parsed the line is kept as-is — dropping evidence the bot did read is the more
    expensive mistake.
    """
    head, _, payload = line.partition("hit(s):")
    if not payload.strip():
        return line
    try:
        hits = json.loads(payload.strip())
    except Exception:
        return line
    if not isinstance(hits, list):
        return line
    left = [h for h in hits
            if not _is_sheet(str((h or {}).get("file") or ""))]
    if len(left) == len(hits):
        return line
    if not left:
        return ""
    return f"{head}hit(s):{json.dumps(left, ensure_ascii=False)}"


def compose_from_plan(plan: image_prompt.ImagePlan,
                      anchors: dict[str, image_prompt.Anchor],
                      profile: prompt_profile.Profile, *,
                      request_text: str,
                      read_paths: Sequence[str] | None = None,
                      snippet_paths: Sequence[str] | None = None,
                      retrieved: str = "") -> image_prompt.Composed:
    """The ONE place a plan becomes a prompt.

    Both live composition paths go through this (the first plan and the correction pass),
    and so does `scripts/image_replay.py` — a replay that rebuilds the composer's call by
    hand measures a different function than the one that paints, which is exactly the
    divergence the v2 rewrite exists to remove.
    """
    return image_prompt.compose_prompt(
        plan, anchors, profile.style,
        foreground=profile.foreground_figures,
        budget_kwargs=_budget_kwargs(profile),
        read_paths=read_paths,
        snippet_paths=snippet_paths,
        retrieved=retrieved,
        request_text=request_text,
        world_rule=profile.world_rule,
        max_clauses_per_figure=profile.clauses_per_figure,
        enforce=IMAGE_CODE_CORRECTIONS)


def _budget_kwargs(profile: prompt_profile.Profile | None = None) -> dict[str, int]:
    p = profile or prompt_profile.load()
    return {"base": p.base_chars,
            "per_figure": p.chars_per_figure,
            "hard_cap": p.max_chars}


async def _correction_pass(*, complete: CompletionFn, system: str, msg: str, out: str,
                          ask: list[str], worth: list[str],
                          meta: agent_loop.AgentTurnMeta,
                          composed: image_prompt.Composed,
                          plan: image_prompt.ImagePlan,
                          anchors: dict[str, image_prompt.Anchor],
                          profile: prompt_profile.Profile, text: str,
                          on_phase: Callable[[str], Any] | None = None,
                          record: image_records.ImageRecord | None = None,
                          ) -> tuple[image_prompt.Composed, image_prompt.ImagePlan]:
    """One corrective turn, then a second composition — with the card restored.

    The model that wrote the plan sees its own sentence and the composer's report
    (``finding_feedback``) plus the lookup nudge, answers a new plan, and the
    composer compares the two plans by open findings and keeps the better one.

    The turn runs inside :class:`_LookupWindow`: when the fix needs the vault and
    the 4070 is painting, this waits for the window to close instead of searching
    with the reranker and embedder stopped.

    Returns ``(composed, plan)`` — the pair to paint, which is the FIRST plan
    unchanged when the pass produced nothing usable or something worse.
    """
    async with _LookupWindow(_needs_vault_fix(worth, composed.findings),
                             on_phase) as window:
        retry_out, retry_meta = await run_agent_loop(
            complete=complete,
            model=DEFAULT_MODEL or "",  # P14 §E: see run_agent_loop's `model: str`
            initial_messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": msg},
                {"role": "assistant", "content": out},
                {"role": "user", "content": "\n\n".join(ask)},
            ],
            answer_instruction=_IMAGE_ANSWER_INSTRUCTION,
            mention_attached_context=False,
            # Its own wall clock: this turn answers with a corrected PLAN, written
            # by a reasoning model at IMAGE_REASONING_EFFORT, after a lookup. The
            # chat loop's 45 s is not that shape.
            budget_seconds=IMAGE_REWRITE_AGENT_BUDGET_SECONDS,
        )
        if record is not None:
            _record_turn(record, retry_out, retry_meta)
    retry = image_prompt.extract_plan(retry_out or "")
    if retry is None:
        log.warning("rewrite: the lookup pass returned no plan — keeping "
                    "the first (%s painted by name)", ", ".join(worth))
        return composed, plan
    opened = (_read_paths_from(meta.tool_calls_detail)
              + _read_paths_from(retry_meta.tool_calls_detail))
    gathered = "\n\n".join(g for g in
                           (meta.gathered_context,
                            retry_meta.gathered_context) if g)
    revised = compose_from_plan(
        retry, anchors, profile, request_text=text,
        read_paths=opened,
        snippet_paths=_snippet_paths_from(gathered, opened),
        retrieved=_vault_evidence(gathered))
    for w in revised.warnings:
        if w.startswith("budget "):
            log.warning("composer budget: %s", w)
        else:
            log.warning("composer: %s", w)
    for f in revised.findings:
        log.info("composer finding (after the correction pass): %s", f.as_line())
    # Round 15 (live, 2026-11-19): asked to move a description into a
    # `look` field, the model answered with a NEW plan whose scene said
    # "Boss Frey, a heavyset badger-folk bandit chief (species not stated
    # in the vault)" — a meta aside the renderer would paint, a "not" in
    # the paintable sentence, and a species finding on top. Two problems
    # answered with four. The composer has BOTH plans in hand, so it
    # compares them and paints the one with fewer open findings.
    before = sum(1 for f in composed.findings if f.fixable)
    after = sum(1 for f in revised.findings if f.fixable)
    if not IMAGE_CODE_CORRECTIONS:
        # The enforce=off arm has no arbitration: the refinement turn's answer is what
        # gets painted, better or worse (analysis §24).
        log.info("rewrite: enforce off — painting the refinement turn's plan as "
                 "answered (%d finding(s) → %d)", before, after)
        return revised, retry
    if after > before:
        log.warning("rewrite: the correction pass answered with a plan "
                    "that composes WORSE (%d open finding(s) → %d) — "
                    "painting the first plan instead", before, after)
        return composed, plan
    # Equal findings is not the same prompt. Live, 2026-11-24: the first plan painted
    # Boss Frey in 215 characters; the correction pass answered with a `look` the
    # composer could not verify, his description collapsed to 98 against a 447 median,
    # and the finding count was identical — so the worse plan was the one painted, and
    # the request came back with only the player characters in it. §22.1 measures the
    # thin block as the figure the renderer leaves out, so a correction that buys no
    # fewer findings is not allowed to make any figure thinner than what it replaced.
    was_thin, now_thin = (image_prompt.thinnest_block(composed),
                          image_prompt.thinnest_block(revised))
    if after == before and now_thin < was_thin:
        log.warning("rewrite: the correction pass left the finding count where it was "
                    "(%d) but thinned the smallest figure block %d → %d characters — "
                    "painting the first plan instead", before, was_thin, now_thin)
        return composed, plan
    log.info("image prompt recomposed after the lookup pass: %d "
             "char(s), %d figure(s), %d tool call(s) in the lookup%s",
             len(revised.prompt), revised.figures,
             len(retry_meta.tool_calls),
             " (after waiting for the card to stop painting)"
             if window.waited else "")
    return revised, retry


async def _rewrite_composed(text: str, complete: CompletionFn,
                            memory_key: Any = None,
                            on_phase: Callable[[str], Any] | None = None,
                            record: image_records.ImageRecord | None = None) -> str:
    """Plan the image with the chat model, then COMPOSE the prompt in code.

    Raises ImageGenError when no usable plan comes back; rewrite_prompt then
    falls back to the older prose path.
    """
    system = _load_plan_system()
    anchors = _load_anchors()
    profile = prompt_profile.load()
    for w in profile.warnings:
        log.warning("campaign profile (%s): %s", profile.source, w)
    prior = _previous_plan_block(memory_key)
    base_msg = _wrap_request(text)
    first_msg = f"{prior}\n\n{base_msg}" if prior else base_msg
    log.info("image plan requested: %s%s", text[:120],
             " (+previous plan injected)" if prior else "")
    for i, msg in enumerate((first_msg, _PLAN_RETRY_NUDGE + base_msg)):
        out, meta = await run_agent_loop(
            complete=complete,
            model=DEFAULT_MODEL or "",  # P14 §E: see run_agent_loop's `model: str`
            system_prompt=system,
            user_message=msg,
            answer_instruction=_IMAGE_ANSWER_INSTRUCTION,
            # No KB context is attached on this path — the paragraph telling the
            # model not to re-verify "what is right there" only ever has the
            # roster PREVIEW in view, and it discourages exactly the lookups a
            # missing NPC appearance needs.
            mention_attached_context=False,
            budget_seconds=IMAGE_REWRITE_AGENT_BUDGET_SECONDS,
        )
        if record is not None:
            _record_turn(record, out, meta)
        out = (out or "").strip()
        if meta.fallback and any(
            s in out.lower()
            for s in ("unexpected error", "couldn't finish that lookup")
        ):
            raise ImageGenError(f"plan unusable ({meta.fallback_reason})")
        plan = image_prompt.extract_plan(out)
        if plan is None:
            if i == 0:
                log.warning("rewrite returned no <image_plan> block (%d chars, "
                            "opens %r) — one corrective retry", len(out),
                            out[:70].replace("\n", " "))
                continue
            raise ImageGenError(
                "rewrite produced no plan block: " + out[:80].replace("\n", " "))
        final_plan = plan
        composed = compose_from_plan(
            plan, anchors, profile,
            request_text=text,
            # An NPC appearance is only painted when it came from a file THIS
            # rewrite read. The live dry run caught the model writing a confident
            # "large badger-folk with grey-black fur" for Boss Frey — a character
            # the vault has no appearance notes for — after making no tool call at
            # all. Verification against the files actually read is the only rule
            # that holds when the model skips the lookup.
            read_paths=_read_paths_from(meta.tool_calls_detail),
            snippet_paths=_snippet_paths_from(
                meta.gathered_context, _read_paths_from(meta.tool_calls_detail)),
            retrieved=_vault_evidence(meta.gathered_context))
        for w in composed.warnings:
            if w.startswith("budget "):
                log.warning("composer budget: %s", w)
            else:
                log.warning("composer: %s", w)
        # #84's enforcement, in code rather than in a rule the model may ignore.
        # A named character the party does not own was supposed to be looked up
        # before being described; when the plan painted it by name anyway — with a
        # `look` it never retrieved, or none at all — the bot runs ONE lookup pass
        # and composes from what that found. Only for names the request itself
        # named: a bystander the model invented is worth dropping, not searching —
        # and "named" is a word-level question, asked of the composer that owns
        # name matching (image_prompt.request_names_this_character).
        worth = [n for n in composed.ungrounded
                 if image_prompt.request_names_this_character(n, text)]
        # What the composer NOTICED but did not fix (analysis §17.3). The composer
        # no longer rewrites the plan's language — it hands the problems back, and
        # this is the turn that hands them back: the model that wrote the plan sees
        # its own sentence, the disagreement, and the request it was answering.
        fixable = [f for f in composed.findings if f.fixable]
        for f in composed.findings:
            log.info("composer finding: %s", f.as_line())
        if record is not None:
            # First plan + first render, so a refinement's effect is diffable (#2).
            _record_composed(record, composed, final_plan)
        ask: list[str] = []
        if worth:
            ask.append(_LOOKUP_NUDGE.replace("{{NAMES}}", ", ".join(worth)))
        if fixable:
            ask.append(image_prompt.finding_feedback(fixable) if IMAGE_CODE_CORRECTIONS
                       else image_prompt.refinement_request(composed.findings,
                                                             composed.prompt))
        elif worth and not IMAGE_CODE_CORRECTIONS:
            ask.append(image_prompt.refinement_request(composed.findings,
                                                        composed.prompt))
        if worth or fixable:
            log.info("rewrite: %d finding(s)%s — one correction pass before "
                     "composing again", len(fixable),
                     (f", {', '.join(worth)} painted by name with no verified "
                      "appearance") if worth else "")
            first_plan = final_plan
            composed, final_plan = await _correction_pass(
                complete=complete, system=system, msg=msg, out=out, ask=ask,
                worth=worth, meta=meta, composed=composed, plan=final_plan,
                anchors=anchors, profile=profile, text=text, on_phase=on_phase,
                record=record)
        else:
            first_plan = final_plan
        if record is not None:
            _record_composed(record, composed, final_plan,
                             refined=final_plan is not first_plan)
        _remember_plan(memory_key, final_plan)
        if composed.invented:
            # The appearance ruling (§24): an NPC description the vault does not contradict is
            # painted, and the log has to say whose description it was.
            log.info("bot's own description painted for: %s (nothing retrieved "
                     "contradicts it)", ", ".join(composed.invented))
        log.info(
            "image prompt composed: %d char(s), %d figure(s) (%d foreground), "
            "%d tool call(s), %d cut(s), %d anchor(s) available%s — %s",
            len(composed.prompt), composed.figures, composed.foreground,
            len(meta.tool_calls), len(composed.cuts), len(anchors),
            " [after retry]" if i else "",
            composed.prompt[:200] + ("…" if len(composed.prompt) > 200 else ""),
        )
        return composed.prompt
    raise ImageGenError("rewrite produced no plan")  # unreachable


async def rewrite_prompt(text: str, memory_key: Any = None,
                         on_phase: Callable[[str], Any] | None = None,
                         record: image_records.ImageRecord | None = None) -> str:
    """Turn a short user request into the prompt the image model gets.

    Runs on the chat backend (its own card) while rag mode is live — call this
    BEFORE ensure_image_mode(): the rewrite's KB tools include the reranker,
    which a mode switch takes offline.

    ``on_phase`` (optional) is called with a phase name when the rewrite PAUSES
    for something outside itself: "awaiting_lookup" when a lookup has to wait for
    a live painting window to close (the fix is reading the vault and dense
    retrieval is skipped while the card paints — see _LookupWindow). Callers use
    it to tell the user instead of going silent.

    Two paths, in order (#84 — analysis doc §9.3):
    1. **plan + composer** — the model answers with an `<image_plan>` block (a
       scene, the figures, their poses, an optional field override, and a
       looked-up `look` for anyone off the roster) and bot_core.image_prompt
       writes the prompt from the vault Visual Anchor fields. Every guarantee the
       policy used to ask for is now structural: style sentence first, each
       character described exactly once, a figure-count line, no negations, a
       budget that compresses the least distinctive clauses first.
    2. **the older prose path** — the model writes the prompt itself. Kept as the
       fallback: when a backend hiccup produces no plan, a hand-written prompt is
       still better than a raw request, and a hand-written prompt that turns out
       to be narration is still rejected.

    The rewrite goes through the SAME bounded tool-calling loop as normal chat
    (bot_core.agent_loop) with the SAME knowledge-base tools, so campaign
    specifics in the request (characters, companions, places, items) are grounded
    instead of invented. Speed is not a concern — reliability is: the loop NEVER
    raises; every failure degrades to a single-turn answer over the gathered
    context. Raises ImageGenError when both paths fail (the caller then paints
    the raw request rather than failing).
    """
    client = _chat_client()
    complete = _make_completer(client)
    try:
        return await _rewrite_composed(text, complete, memory_key,
                                       on_phase=on_phase, record=record)
    except ImageGenError as exc:
        log.warning("composed rewrite unavailable (%s) — falling back to the "
                    "prose rewrite path", str(exc)[:160])
        if record is not None:
            record.error = f"plan path failed: {exc}"[:400]
    except Exception as exc:  # noqa: BLE001 — a composer bug must never block a paint
        log.exception("composer path failed unexpectedly (%s) — falling back to the "
                      "prose rewrite path", exc)
        if record is not None:
            record.error = f"composer crashed: {type(exc).__name__}: {exc}"[:400]
    return await _rewrite_prose(text, complete)


async def _rewrite_prose(text: str, complete: CompletionFn) -> str:
    """The pre-#84 path: the model writes the whole prompt itself."""
    log.info("prompt rewrite started (prose path): %s", text[:120])
    system = _load_rewrite_system()
    try:
        # First the request as given; if the answer turns out to be narration
        # rather than a prompt, ONE corrective retry (see _RETRY_NUDGE).
        for i, msg in enumerate((text, _RETRY_NUDGE + text)):
            out, meta = await run_agent_loop(
                complete=complete,
                model=DEFAULT_MODEL or "",  # P14 §E: see run_agent_loop's `model: str`
                system_prompt=system,
                user_message=msg,
                budget_seconds=IMAGE_REWRITE_AGENT_BUDGET_SECONDS,
            )
            out = (out or "").strip().strip('"')
            if not out:
                raise ImageGenError("empty rewrite")
            # The loop NEVER raises — on total backend failure it returns an
            # apology sentence instead of a prompt. Those sentinels must fall
            # back to the RAW user prompt, not be painted.
            if meta.fallback and any(
                s in out.lower()
                for s in ("unexpected error", "couldn't finish that lookup")
            ):
                raise ImageGenError(f"rewrite unusable ({meta.fallback_reason})")
            # Defense in depth: a mangled tool-call fragment is never a usable
            # image prompt (the loop already rejects these — but the fallback
            # single-turn path can still emit one, observed live 2026-10-28).
            if looks_like_tool_call_fragment(out):
                raise ImageGenError(
                    "rewrite returned a tool-call fragment: " + out[:80].replace("\n", " "))
            if not looks_like_image_prompt(out):
                if i == 0:
                    log.warning(
                        "rewrite answer is not a prompt (%d chars, opens %r) — "
                        "one corrective retry", len(out), out[:70].replace("\n", " "))
                    continue
                raise ImageGenError(
                    "rewrite produced no prompt (base style sentence absent): "
                    + out[:80].replace("\n", " "))
            log.info(
                "prompt rewrite done: %d iteration(s), tools=%s fallback=%s%s%s — %s",
                meta.iterations, ",".join(meta.tool_calls) or "-",
                meta.fallback,
                f" ({meta.fallback_reason})" if meta.fallback else "",
                " [after retry]" if i else "",
                out[:200] + ("…" if len(out) > 200 else ""),
            )
            return out
        raise ImageGenError("rewrite produced no prompt")  # unreachable
    except ImageGenError:
        raise
    except Exception as e:  # noqa: BLE001 — fall back to raw prompt in the caller
        raise ImageGenError(f"prompt rewrite failed: {e.__class__.__name__}") from e



# ── A lookup that arrives mid-painting waits for the card ─────────────
# The rewrite runs on the CHAT card, but its KB tools run on the 4070: while a
# painting window is open the dense leg is skipped (RAG_IMAGE_MODE_LEXICAL_ONLY)
# and the reranker is stopped outright (live 2026-11-19: a second /image rewrote
# at 15:00:54, inside the first one's window that opened at 15:00:35 —
# "Retrieval GPU mode: rag → image (dense leg skipped while image)").
#
# So a rewrite whose fix is READING the vault must not answer with lexical-only
# guesses. But it must not idle either: the window restores rag mode on its way
# out anyway, so queueing behind it is free. Findings the model fixes from its
# own words (a collective subject, a repeated name, a meta aside) never wait —
# they need no retrieval, and making them wait would just cost the user time.
_VAULT_FIX_CODES = frozenset({
    "figure_ungrounded", "identity_left_in_scene", "look_contradicted",
})


def _card_is_painting() -> bool:
    """True while kb.retrievers knows the 4070 is in image mode — the state where
    the embedder and reranker are stopped and a KB search is lexical-only."""
    try:
        from kb.retrievers import get_gpu_mode
        return get_gpu_mode() == "image"
    except Exception:  # noqa: BLE001 — a mode probe must never break a rewrite
        return False


def _needs_vault_fix(worth: list[str], findings: Sequence[image_prompt.Finding]) -> str:
    """Why this rewrite needs the sidecars live ("" when it does not)."""
    if worth:
        return "named with no verified appearance: " + ", ".join(worth)
    codes = sorted({f.code for f in findings if f.code in _VAULT_FIX_CODES})
    if codes:
        return "fix is reading the vault: " + ", ".join(codes)
    return ""


def _release_late(task: "asyncio.Task[bool]", lock: asyncio.Lock) -> None:
    """An acquire that landed AFTER the wait gave up hands the lock straight back.

    The lock travels with the callback: releasing whatever ``card_lock()``
    happens to return at callback time could hand back a DIFFERENT lock than
    the one that was acquired.
    """
    try:
        if not task.cancelled() and task.result():
            lock.release()
            log.debug("rewrite: a late generation-lock acquisition was released")
    except Exception as e:  # noqa: BLE001 — best-effort by design
        log.debug("late generation-lock release failed: %s", e)


class _LookupWindow:
    """Async context manager: hold a lookup pass behind a live painting window.

    Entered UNCONDITIONALLY (a no-op unless a vault fix is needed while the card
    is in image mode), so the call site reads as one shape:

        async with _LookupWindow(_needs_vault_fix(...), on_phase):
            retry_out, retry_meta = await run_agent_loop(...)

    Three states, in the order they are checked:
    1. card painting inside one of OUR generation windows → queue behind it. By
       the time the lock is ours the window's own rag restore has run (or a
       held window is open, which we then end — a lookup needs rag mode).
    2. card in image mode with NO window of ours → someone else put it there
       (a manual `scripts/gpu_switch.sh image`). Not ours to end: running
       someone else's diffusion model off the card because a lookup was wanted
       is not this bot's call, so the lookup runs degraded and the log says why.
    3. the window outlives IMAGE_REWRITE_LOOKUP_WAIT_S → proceed degraded
       (lexical-only) rather than hold the user's request hostage.

    Scope: this wraps the CORRECTION pass, not the model's first turn. That first
    turn's thinking overlaps the painting window for free (the GPU is idle while
    the chat model reasons), and the composer's report of ungrounded names is
    precisely what brings a lookup back here, where the sidecars are live.
    """

    def __init__(self, reason: str, on_phase: Callable[[str], Any] | None = None):
        self._reason = reason
        self._on_phase = on_phase
        self._held = False
        self.waited = False          # a window was actually waited out
        self._lock: asyncio.Lock | None = None

    async def __aenter__(self) -> "_LookupWindow":
        if not self._reason or not _card_is_painting():
            return self
        if not image_backend.card_lock().locked():
            log.warning("rewrite: %s — the card is in image mode OUTSIDE a "
                        "generation window, so the lookup runs lexical-only "
                        "(scripts/gpu_switch.sh rag restores the sidecars)",
                        self._reason)
            return self
        log.info("rewrite: %s — the card is painting, so the lookup waits for "
                 "that window to close (its rag restore brings the reranker and "
                 "embedder back)", self._reason)
        await image_backend.emit_phase(self._on_phase, "awaiting_lookup")
        lock = self._lock = image_backend.card_lock()
        acquire = asyncio.ensure_future(lock.acquire())
        try:
            # shield(): the timeout must cancel the WAIT, never the acquisition —
            # a cancelled acquire is how a lock gets left held.
            await asyncio.wait_for(asyncio.shield(acquire),
                                   timeout=IMAGE_REWRITE_LOOKUP_WAIT_S)
        except (asyncio.TimeoutError, TimeoutError):
            acquire.add_done_callback(lambda t: _release_late(t, lock))
            log.warning("rewrite: the painting window did not close within %.0f s "
                        "(IMAGE_REWRITE_LOOKUP_WAIT_S) — running the lookup "
                        "degraded (lexical-only)", IMAGE_REWRITE_LOOKUP_WAIT_S)
            return self
        except asyncio.CancelledError:
            acquire.add_done_callback(lambda t: _release_late(t, lock))
            raise
        self._held = True
        self.waited = True
        if _card_is_painting():
            # The window either armed an IMAGE_MODE_HOLD_S hold or its restore
            # failed. A lookup needs rag mode, so end it now — the generation
            # that follows re-switches, and it re-switches from a clean state.
            try:
                log.info("rewrite: still image mode after the window closed — "
                         "restoring rag before the lookup")
                await image_backend.restore_rag_mode()
            except Exception as e:  # noqa: BLE001 — degraded beats stuck
                log.warning("rewrite: restoring rag for the lookup failed (%s) "
                            "— running the lookup lexical-only", e)
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None,
                        exc: BaseException | None,
                        tb: TracebackType | None) -> bool:
        if self._held:
            self._held = False
            if self._lock is not None:
                self._lock.release()
        return False


def resolve_size(raw: str | None) -> int | None:
    """Parse an optional ``--size`` flag value; clamp to [256, IMAGE_MAX_SIZE].
    Returns None → caller uses IMAGE_DEFAULT_SIZE."""
    if raw is None or not str(raw).strip():
        return None
    try:
        n = int(str(raw).strip())
    except ValueError:
        raise ImageGenError(f"invalid size {raw!r} — give a number of pixels (e.g. 1024)")
    if n < 256:
        return 256
    return min(n, IMAGE_MAX_SIZE)


async def prepare_prompt(text: str, raw: bool = False,
                         memory_key: Any = None,
                         on_phase: Callable[[str], Any] | None = None,
                         record: image_records.ImageRecord | None = None) -> str:
    """Final prompt for the image backend: rewrite via the chat model unless
    ``raw`` (verbatim passthrough).  A failed rewrite degrades to the raw
    text (never blocks a generation over a rewrite hiccup).

    Shared by the live path and the dry-run mode (#65b) so both see exactly
    what would be sent. ``memory_key`` (usually ``(guild_id, channel_id)``)
    lets a follow-up request in the same channel see the previous plan.
    ``on_phase`` forwards to :func:`rewrite_prompt` (progress for a wait the
    rewrite cannot avoid).
    """
    text = (text or "").strip()
    rec = record
    if not text:
        return ""
    if rec is None:
        rec = image_records.begin(
            request=text, source="rewrite",
            # memory_key is (guild, channel) on the live path; anything else is not a
            # channel and must not be recorded as one.
            channel=memory_key if isinstance(memory_key, tuple) and len(memory_key) == 2 else None,
            model=DEFAULT_MODEL or "")
    started = time.perf_counter()
    try:
        if raw:
            rec.prompt, rec.timings["compose_s"] = text, 0.0
            return text
        prompt = await rewrite_prompt(text, memory_key, on_phase=on_phase, record=rec)
        # The prose fallback returns here too (step 4 deletes it): record what it wrote.
        rec.prompt = prompt
        return prompt
    except ImageGenError as exc:
        log.warning("prompt rewrite failed (%s) — using the raw prompt", exc)
        rec.error = f"{type(exc).__name__}: {exc}"[:400]
        rec.prompt = text
        return text
    finally:
        rec.timings["compose_s"] = round(time.perf_counter() - started, 1)
        # Stage line 1 of 2 (the paint line follows from image_backend, same id).
        image_records.write(rec)




