"""Application settings — all environment variables with defaults, typed."""
from __future__ import annotations

import logging
import os
import pathlib

# ═══ Helper functions ════════════════════════════════════════════════════

def _safe_int(value: str | None, default: int) -> int:
    try:
        return int(value) if value else default
    except ValueError:
        return default


def _safe_float(value: str | None, default: float) -> float:
    try:
        return float(value) if value else default
    except (ValueError, TypeError):
        return default


def _safe_bool(value: str | None, default: bool) -> bool:
    """Parse a boolean-ish env var robustly (P3 #32).

    The codebase previously scattered ad-hoc ``os.getenv(...) not in
    ("0", "false", "no")`` checks, which mis-parsed capitalised values (e.g.
    ``False``/``No`` were treated as *true*) and were inconsistent with one
    another.  This single helper is the one place that decides how bool-ish
    strings are read: explicit falsy tokens are False, explicit truthy tokens
    are True, and anything else (empty, unset, unrecognised) falls back to
    *default*.  Case and surrounding whitespace are ignored.
    """
    if value is None:
        return default
    v = value.strip().lower()
    if not v:
        return default
    if v in ("1", "true", "yes", "on", "y", "t"):
        return True
    if v in ("0", "false", "no", "off", "n", "f"):
        return False
    return default


def _settings_log() -> logging.Logger:
    """Logger for setting-contract warnings (resolved on use: this module is
    imported before logging is necessarily configured)."""
    return logging.getLogger("bot.config.settings")


# ── Numeric knobs: parse-safe is not the same as usable ───────────────
# _safe_int/_safe_float answer "this is not a number".  They cannot answer
# "this is a number that breaks the feature it configures", and a sweep of
# every numeric knob in this file found both halves of that bug:
#
#   a TIMEOUT of 0    httpx.AsyncClient(timeout=0) really does set
#                     connect=read=pool=0 (verified on the installed httpx), so
#                     EMBED_TIMEOUT=0 made EVERY embedding call fail at once
#                     (kb/embedder.py:136) and RERANK_TIMEOUT_SECONDS=0 did the
#                     same to the reranker (kb/reranker.py:100, :325) — retrieval
#                     silently loses the reranker AND the agent-mode score gate
#                     can never fire.  A chat timeout of 0 fails every /ai turn.
#   a BUDGET of 0     RAG_AGENT_BUDGET_SECONDS=0 ends the agent loop before its
#                     first turn and RAG_REWRITE_BUDGET_SECONDS=0 silently drops
#                     every query expansion: the feature stays "on" and stops
#                     contributing, with nothing in the log saying so.
# For those, a value below the usable minimum is treated the way a malformed
# value is — named in the log and raised to the minimum, so the setting still
# points where the operator pointed instead of switching a feature off.
#
# Knobs whose ZERO THIS FILE DOCUMENTS are deliberately left alone
# (AI_HEALTH_CHECK_INTERVAL, IMAGE_MODE_HOLD_S, CONTEXTUAL_FILL_BATCH_PAUSE_S,
# CONTEXTUAL_FILL_RECHECK_S, CONTEXTUAL_FILL_MAX_ROUNDS,
# OBSIDIAN_VAULT_PULL_INTERVAL, RAG_SIDECAR_CIRCUIT_COOLDOWN_S,
# RERANK_MAX_CHARS, RAG_ATTACH_FLOOR, RAG_MIN_ATTACH_SCORE,
# SUMMARY_CALL_MAX_TOKENS, IMAGE_PROMPT_MAX_CLAUSES_PER_FIGURE,
# CONTEXTUAL_REEMBED_WINDOW) — tests/test_config_settings.py pins both lists so
# a later sweep cannot turn one into the other by accident.
_MIN_TIMEOUT_S = 1.0


def _positive_int(name: str, raw: str | None, default: int, *, minimum: int = 1) -> int:
    value = _safe_int(raw, default)
    if value < minimum:
        _settings_log().warning(
            "%s=%r is below the usable minimum %d; using %d instead.",
            name, raw, minimum, minimum)
        return minimum
    return value


def _positive_float(name: str, raw: str | None, default: float,
                    *, minimum: float = _MIN_TIMEOUT_S) -> float:
    value = _safe_float(raw, default)
    if value < minimum:
        _settings_log().warning(
            "%s=%r is below the usable minimum %s; using %s instead.",
            name, raw, minimum, minimum)
        return minimum
    return value


def _loud_zero(name: str, value: int, what_it_disables: str) -> int:
    """Keep a zero the operator asked for, but say out loud what it switches off.

    These are COUNTS where 0 is accepted today, is not documented as an "off"
    switch, and quietly removes the feature's output — the value is kept (a zero
    budget is a legitimate choice), the silence is not.  A negative value is
    worse than zero here: RAG_MAX_DOCS=-1 slices [:-1] and drops the LAST
    attached document while keeping the rest, which reads as retrieval noise.
    """
    if value <= 0:
        _settings_log().warning(
            "%s=%r: %s  (this is applied silently — if you did not mean it, the "
            "feature looks like it is running and is not).",
            name, value, what_it_disables)
    return value


def _history_reset_flag(value: str | None) -> bool:
    """Read CHAT_HISTORY_RESET: "clear" (or any truthy token) clears history on
    startup; anything else keeps it.

    Until the QA sweep this was a SECOND boolean parser with a different token
    set from ``_safe_bool`` — the file's own comment at the definition site
    ("boolean flag", §3.6) and ``_safe_bool``'s docstring ("this single helper
    is the one place that decides how bool-ish strings are read") both said
    otherwise.  Measured on the previous code:

        CHAT_HISTORY_RESET=on    -> this helper: False   _safe_bool: True
        CHAT_HISTORY_RESET=y     -> this helper: False   _safe_bool: True
        CHAT_HISTORY_RESET=clear -> this helper: True    _safe_bool: False

    so "on" left the history in place while every other flag in the file
    switched on, and the sentinel was the only way to get what "on" said.
    Now it is _safe_bool's semantics plus the "clear" sentinel the knob has
    always accepted.
    """
    if value and value.strip().lower() == "clear":
        return True
    return _safe_bool(value, False)



# ════════════════════════════════════
#  DISCORD
# ════════════════════════════════════
DISCORD_TOKEN: str = os.getenv("DISCORD_BOT_TOKEN", "")

# ════════════════════════════════════
#  AI PROVIDER (any OpenAI-compatible)
# ════════════════════════════════════
INFER_URL: str = os.getenv("INFER_URL", "http://127.0.0.1:11434/v1")
INFER_API_KEY: str = os.getenv("INFER_API_KEY", "")  # sometimes empty for local
# Optional dedicated endpoint for the /embeddings API (index builds). When the
# chat backend doesn't serve embedding models, point EMBED_URL at the backend
# that does (e.g. unsloth studio with bge-m3 loaded) so chat and index writes
# never force a model swap on either side. Defaults to INFER_URL/INFER_API_KEY.
EMBED_URL: str = os.getenv("EMBED_URL", "") or INFER_URL
EMBED_API_KEY: str = os.getenv("EMBED_API_KEY", "") or INFER_API_KEY

# ── Image generation (/generate_image, #42) ────────────────────────
# Unsloth Studio diffusion via the OpenAI-compatible /v1/images/generations
# endpoint. GPU-split (2026-11, feat/image-gpu-split): the image backend is a
# SEPARATE server from chat — Studio lives on the 4070 (GPU 0) and the chat
# backend (Strata) on the 5070 (GPU 1). The swap era (image load evicting the
# resident chat model) is over; the 4070 instead alternates between
# "image" mode (image model loaded) and "rag" mode (reranker + embedder
# loaded), switched by the gpu-switch helper around each generation.
# Defaults fall back to the chat backend, so behaviour is unchanged until
# IMAGE_INFER_URL is set in .env.
# Empty IMAGE_MODEL = feature disabled (command replies "not configured").
IMAGE_MODEL: str = os.getenv("IMAGE_MODEL", "")
# Dedicated image-backend host + key (Studio); empty = INFER_URL/INFER_API_KEY.
IMAGE_INFER_URL: str = os.getenv("IMAGE_INFER_URL", "") or INFER_URL
IMAGE_INFER_API_KEY: str = os.getenv("IMAGE_INFER_API_KEY", "") or INFER_API_KEY
# Load params for single-file GGUF image repos (Studio images/load):
IMAGE_GGUF_FILENAME: str = os.getenv("IMAGE_GGUF_FILENAME", "qwen-image-2.1-turbo-Q4_K_M.gguf")
# GPU id(s) the image model loads onto — 4070 Ti SUPER (GPU 0) since the
# GPU split; the 5070 belongs to chat alone.
IMAGE_GPU_IDS: list[int] = [
    int(part)
    for part in os.getenv("IMAGE_GPU_IDS", "0").replace(",", " ").split()
    if part.lstrip("-").isdigit()
] or [0]  # a garbage/empty value must never mean "no GPU"
# Measured footprint (Q4_K_M, logs + published Q4 pipeline math): ~12.5 GiB
# resident; the transient diffusion working set grows with resolution, so cap
# the default size.
# The cap was the comment, not the code: IMAGE_MAX_SIZE was applied to an
# explicit --size by bot_core/images.py::resolve_size (clamped to [256,
# IMAGE_MAX_SIZE]) and NEVER to the default — images.py uses `size or
# IMAGE_DEFAULT_SIZE`, so IMAGE_DEFAULT_SIZE=4096 with IMAGE_MAX_SIZE=2048
# painted 4096 (verified). MAX first, then DEFAULT bounded by it and reported:
# the order matters, which is why the two lines are now in that order.
IMAGE_MAX_SIZE: int = _positive_int("IMAGE_MAX_SIZE", os.getenv("IMAGE_MAX_SIZE"), 2048, minimum=256)
_IMAGE_DEFAULT_SIZE: int = _positive_int(
    "IMAGE_DEFAULT_SIZE", os.getenv("IMAGE_DEFAULT_SIZE"), 1024, minimum=256)
if _IMAGE_DEFAULT_SIZE > IMAGE_MAX_SIZE:
    _settings_log().warning(
        "IMAGE_DEFAULT_SIZE=%d exceeds IMAGE_MAX_SIZE=%d; the default is capped to "
        "the max. An uncapped default paints at a resolution the cap exists to "
        "refuse: the diffusion working set grows with resolution and the image "
        "model shares the 4070 with the RAG sidecars.",
        _IMAGE_DEFAULT_SIZE, IMAGE_MAX_SIZE)
IMAGE_DEFAULT_SIZE: int = min(_IMAGE_DEFAULT_SIZE, IMAGE_MAX_SIZE)
# ── GPU mode switching (rag ⇄ image on the 4070) ───────────────────
# The gpu-switch helper service (scripts/gpu_switch_helper.py, compose service
# "gpu-switch") wraps: compose stop/start of reranker-llama + embedder-llama
# and Studio images/load|unload. The bot asks for "image" mode right BEFORE
# painting (prompt rewrite always runs first, with RAG live) and for "rag"
# mode afterwards — chat completions on the other card are never affected.
# Empty GPU_SWITCH_URL = no automatic switching (generation requires the
# card to be switched manually via scripts/gpu_switch.sh).
GPU_SWITCH_URL: str = os.getenv("GPU_SWITCH_URL", "").rstrip("/")
# Bot startup heals a card left image-side by a crash / killed hold window:
# rag mode is the bot's steady state (a startup restore is idempotent and
# costs ~one GET when already rag). Set false if you intentionally keep the
# 4070 in image mode while the bot is up.
GPU_HEAL_ON_START: bool = _safe_bool(os.getenv("GPU_HEAL_ON_START"), True)
# Keep "image" mode this long after a generation so back-to-back
# /generate_image calls skip the double switch (0 = switch back immediately).
IMAGE_MODE_HOLD_S: float = _safe_float(os.getenv("IMAGE_MODE_HOLD_S"), 0.0)
# A prompt rewrite that needs a VAULT lookup while the card is painting waits
# this long for the generation window to close — the switch back to rag mode
# that ends the window brings the reranker and embedder back, so the lookup
# costs no extra wall clock. Past this point it runs degraded (lexical-only)
# rather than waiting forever. See bot_core/images.py::_LookupWindow.
#
# 180 s, not the 900 s the mechanism was first written with: the wait is paid
# by a person watching one Discord message, and a generation window plus the
# model's own turns already fill most of it. Measured live (probe 1, S2): the
# wait a real back-to-back pair actually needed was 3 s — a lookup that has to
# wait the whole cap is a lookup that would be better served by the vault note
# carrying the appearance. Degraded is not failed: lexical search still returns
# the sheet, without the reranker's ordering.
IMAGE_REWRITE_LOOKUP_WAIT_S: float = _safe_float(
    os.getenv("IMAGE_REWRITE_LOOKUP_WAIT_S"), 180.0)
# The agent-loop wall clock for an IMAGE rewrite, separate from the chat RAG
# loop's RAG_AGENT_BUDGET_SECONDS (45 s). The two paths are not comparable:
# the chat loop's turns pick tools, the rewrite's last turn is an ANSWER a
# reasoning model writes at IMAGE_REASONING_EFFORT (measured ~52 s median at
# medium on the live backend, §12), and a batched NPC lookup adds a tool round
# trip on top. Sharing the 45 s made a live rewrite hit the wall-clock fallback
# with nothing slow but the model's own thinking (probe 3, 2026-11-20): the loop
# ended early and the plan came out of a single-turn summary. This is a cap on
# a pathological backend, not a licence to think longer — a normal rewrite lands
# well inside it.
IMAGE_REWRITE_AGENT_BUDGET_SECONDS: float = _safe_float(
    os.getenv("IMAGE_REWRITE_AGENT_BUDGET_SECONDS"), 120.0)
GPU_SWITCH_TIMEOUT_S: float = _positive_float("GPU_SWITCH_TIMEOUT_S", os.getenv("GPU_SWITCH_TIMEOUT_S"), 420.0)
# Negative prompt for the diffusion model (what to steer AWAY from). Mirrors
# the hard rules of the rewrite system prompt (no humans / no modern objects)
# plus standard quality guards — as negative conditioning, which Qwen-Image
# supports as a first-class input. Override via IMAGE_NEGATIVE_PROMPT.
# NOTE: deliberately NO generic text/words/letters here — the user may want
# readable text in the image ("...holding a plan reading 'Prototype V'"), and a
# blanket negative would fight that. Only AI-artifact lettering is suppressed.
_DEFAULT_IMAGE_NEGATIVE_PROMPT = (
    "humans, human, person, realistic human face,"
    " watermark, signature, username,"
    " modern objects, car, smartphone, plastic, neon,"
    " blurry, lowres, bad anatomy, extra limbs, deformed, cropped out of frame,"
    " duplicate of the same character, identical clone of a character,"
    " doppelganger of a main figure"
)
IMAGE_NEGATIVE_PROMPT: str = os.getenv("IMAGE_NEGATIVE_PROMPT", _DEFAULT_IMAGE_NEGATIVE_PROMPT).strip()
# ── Prompt composer budget (#84) ───────────────────────────────────
# The final prompt is assembled by bot_core.image_prompt from the rewrite
# model's PLAN plus the vault Visual Anchor fields, so its length is a budget
# we control rather than whatever a 3-bit model managed to write. It scales
# with the cast because the anchors ARE the content: six full Visual Anchors +
# scene line measure 3,566 characters, and "every requested character beats
# brevity" is the plan contract's own rule (prompts/image_plan_system.md).
# Over budget, the composer compresses the LEAST distinctive clauses first and
# logs what it cut.
IMAGE_PROMPT_BASE_CHARS: int = _safe_int(os.getenv("IMAGE_PROMPT_BASE_CHARS"), 1100)
#: Room per named figure inside `budget = min(IMAGE_PROMPT_MAX_CHARS, base + per_figure x
#: figures)`. **620 since 2026-12-06** (was 420): with 420 a six-figure party was budgeted at
#: 3 620 and the ladder cut mood, palette and quirks EVERY time — the 4 800 ceiling was
#: unreachable below nine figures. Replaying all 162 recorded plans of 2026-12-05: 420 gives
#: 132 cuts (106 of them in 3-8-figure plans), 620 gives 51 (25), and NO prompt exceeds the
#: 4 800 ceiling either way. The per-figure floor still protects the thin block.
IMAGE_PROMPT_CHARS_PER_FIGURE: int = _safe_int(
    os.getenv("IMAGE_PROMPT_CHARS_PER_FIGURE"), 620)
#: Hard ceiling regardless of figure count. Raised 3 600 → 4 800 on 2026-12-05 after the
#: batch measured what the OLD ceiling cost: at eight figures the ladder compressed 18
#: clauses and took Marvin's "teacup-shaped metal body" and "articulated brass-and-steel
#: limbs" — the repeat painted without that cut was the brass machine, the one with it was
#: a furry animal with goggles. 4 800 = 1 100 + 420 x 8.8, i.e. an eight-figure party fits
#: its anchors without compression; the per-figure floor still protects the thin block.
IMAGE_PROMPT_MAX_CHARS: int = _safe_int(os.getenv("IMAGE_PROMPT_MAX_CHARS"), 4800)
# Named figures painted in the front group; the rest are painted "behind them,
# smaller and softer" — the measured model cannot hold six equally-detailed
# figures in one 1024² frame (docs/internal/IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md).
IMAGE_PROMPT_FOREGROUND_FIGURES: int = _safe_int(
    os.getenv("IMAGE_PROMPT_FOREGROUND_FIGURES"), 4)
# 0 = off. When set, the budget ladder takes its clauses out of the figures that are
# holding MORE of them than this, before it takes any from the thin ones: a prompt
# that spends 124 tokens on one character and 16 on the next is what the shipped
# ladder produces, and the ceiling ladder — every character treated the same —
# painted 8/8 and 12/12 (analysis §22). Off until the A/B measures a number.
#: The per-figure FLOOR: the budget ladder may not cut a character's block below
#: this. Measured (analysis §22.1): the figure the renderer leaves out is the THIN
#: one, and the old ladder reached its cap by shaving those same thin blocks. A cast
#: whose floor no longer fits under IMAGE_PROMPT_MAX_CHARS is too crowded for one
#: frame — that is what IMAGE_PROMPT_FRAME_SPLIT_AT is for.
#: Write the bot's invented NPC looks into the vault (`Characters/Improvised NPCs.md`), so the
#: same bandit is painted the same way twice instead of four different bandits in one session.
#: A dedicated note, never a character sheet; an existing line is never overwritten. Off = every
#: request invents afresh (`bot_core/npc_notes.py`).
IMAGE_NPC_WRITEBACK: bool = _safe_bool(os.getenv("IMAGE_NPC_WRITEBACK"), True)

#: What delivered images are encoded as (backlog #88). Studio hands back a PNG of 2.5–3.6 MB;
#: webp at this quality is 12–14% of that with no visible difference in the 2x crops measured
#: on real renders (`data/image_probes/2026-12-06_webp/MEASURE.md`: q92 11% / 37.6 dB, q95
#: 13.7% / 38.3 dB, q100 18% / 38.8 dB, lossless 48% / exact). 0 = ship the PNG as painted.
#: `bot_core/image_format.to_webp` is the only encoder in the tree.
IMAGE_WEBP_QUALITY: int = _safe_int(os.getenv("IMAGE_WEBP_QUALITY"), 95)

IMAGE_PROMPT_MIN_FIGURE_CHARS: int = _safe_int(
    os.getenv("IMAGE_PROMPT_MIN_FIGURE_CHARS"), 300)

#: Frame split: when a plan names MORE figures than this, the same request is painted
#: as multi frames (1/2, 2/2) in ONE image-mode window instead of one crowded prompt.
#: 0 = off. The number is a measurement (step 12 of the v2 plan: arms 5/6/7/8), not a
#: guess: 6/6 and 7/7 painted twice on 2026-12-05, while §17's clean runs painted 8/8
#: and 12/12 with ~50-70 tokens per figure.
IMAGE_PROMPT_FRAME_SPLIT_AT: int = _safe_int(
    os.getenv("IMAGE_PROMPT_FRAME_SPLIT_AT"), 0)

# ── Per-request record (pipeline v2, step 2) ───────────────────────
# Every image request writes two JSON lines (a "rewrite" and a "paint" stage, same
# request_id) with the plan, the tool turns, the evidence, the findings and the final
# prompt — see bot_core/image_records.py. This is the A/B harness the rewrite is
# measured with (`scripts/image_replay.py` re-renders the recorded PLAN through the
# current composer). Cheap (a few KB per request); disable only to silence it.
IMAGE_RECORD_ENABLED: bool = _safe_bool(os.getenv("IMAGE_RECORD_ENABLED"), True)
# Empty = <KB_PATH>/../image_records, i.e. `data/image_records` (inside the bind mount,
# so records are readable from the host).
IMAGE_RECORD_DIR: str = os.getenv("IMAGE_RECORD_DIR", "").strip()

# One sentence of CAMPAIGN DATA saying what kind of beings exist in the world (in a
# Humblewood deployment: that every figure is animal-folk, so an undescribed bandit is
# not painted as a person). It rides in the style sentence, which the composer's budget
# ladder never cuts, and the composer neither reads it nor reasons about it — a
# human-world campaign writes different text or leaves the line out.
# The WORDING lives in the profile file, not here: it is the `world_rule` line of
# <KB_PATH>/Campaign Prompt Profile.md (docs/campaign-profile.md). This is only the
# override for a deployment that wants different wording than its profile has, and an
# empty value disables the sentence entirely. (Until 2026-11-20 this was
# `IMAGE_ANIMAL_FLOOR`; the old name still works.)
IMAGE_WORLD_RULE: str = os.getenv("IMAGE_WORLD_RULE",
                                  os.getenv("IMAGE_ANIMAL_FLOOR", "")).strip()
IMAGE_GEN_TIMEOUT_S: float = _positive_float("IMAGE_GEN_TIMEOUT_S", os.getenv("IMAGE_GEN_TIMEOUT_S"), 600.0)
IMAGE_LOAD_TIMEOUT_S: float = _positive_float("IMAGE_LOAD_TIMEOUT_S", os.getenv("IMAGE_LOAD_TIMEOUT_S"), 300.0)
# (Image-backend base WITHOUT the /v1 suffix — Studio's management API
# (/api/inference/...) lives on the bare host; derived in bot_core/images.py.)

# ════════════════════════════════════
#  CHARACTER defaults (per-char in characters.json)
# ════════════════════════════════════
DEFAULT_MODEL: str | None = os.getenv("MODEL_NAME")
DEFAULT_SYSTEM_PROMPT: str = os.getenv("SYSTEM_PROMPT", "")
# Global response-format appendix, added to EVERY character's system prompt
# (kept out of characters.json so persona files stay clean).  Fixes the model
# compressing D&D stat blocks into one semicolon-separated run-on sentence.
STAT_BLOCK_FORMAT_RULES: str = os.getenv(
    "STAT_BLOCK_FORMAT_RULES",
    (
        "\n\n<stat-block-format>\n"
        "Discord wraps text at ~40 monospace chars on mobile and ~75 on "
        "desktop, so column alignment only survives when NO line wraps. "
        "Format D&D content accordingly: never one long semicolon-separated "
        "sentence, never a wide table, and NEVER dash/em-dash placeholders "
        "for missing values (omit them instead).\n"
        "1) STAT BLOCKS: name line in normal markdown, then a NARROW fenced "
        "code block (``` ... ```), max ~40 chars per line, at most 3 short "
        "columns, e.g. for an Awakened Tree:\n"
        "**Awakened Tree** *(Huge Plant, Neutral)* · CR 2\n"
        "```\n"
        "AC 13    HP 59 (7d12+14)   Speed 20 ft.\n"
        "STR 19 (+4)  DEX 6 (-2)   CON 15 (+2)\n"
        "INT 10 (+0)  WIS 10 (+0)  CHA 7 (-2)\n"
        "Vuln: Fire · Res: Bludgeoning, Piercing\n"
        "```\n"
        "Align columns with spaces; last line(s): only notable traits. "
        "Always close the fence.\n"
        "2) COMPARISONS / MULTI-COLUMN DATA (armor, weapons, items, class "
        "tables): NO code fence, NO pipe tables (| ... |), NEVER HTML "
        "(<table>, <tr>, <td> — Discord renders it as raw text). One entry "
        "per line: bold name, a colon, then labeled values separated by "
        "\" · \". Keep EVERY line under ~60 characters — label every value so "
        "NO header row is needed, OMIT empty or not-yet-applicable values "
        "entirely (no dash placeholders), and give long text values (feature "
        "names, descriptions) their own labeled line directly under the "
        "entry, e.g.:\n"
        "**Hide Armor**: AC 12 + Dex (max 2) · Weight 12 lb. · Cost 10 GP\n"
        "**Wizard, Level 1**: Prof +2 · Cantrips 3 · Prepared 4 · Slots 2\n"
        "Features: Spellcasting, Ritual Adept, Arcane Recovery\n"
        "**Wizard, Level 5**: Prof +3 · Cantrips 4 · Prepared 9 · Slots 4/3/2\n"
        "Feature: Memorize Spell\n"
        "Short lines wrap gracefully on any device.\n"
        "</stat-block-format>"
    ),
)
# Global campaign-continuity appendix, added to EVERY character's system prompt
# (same pattern as STAT_BLOCK_FORMAT_RULES). Session logs in the KB are a
# CHRONOLOGICAL record — one numbered folder per session (SESSION_<NN>) — and
# retrieval can easily
# surface an older session's "open threads" list without the newer one that
# resolved them. This tells the model to treat the newest session as the current
# state of the story and merge across sessions instead of copying stale lists.
SESSION_LOG_CHRONOLOGY_RULES: str = os.getenv(
    "SESSION_LOG_CHRONOLOGY_RULES",
    (
        "\n\n<campaign-session-logs>\n"
        "The campaign's session notes (SessionLogs) are a CHRONOLOGICAL record: "
        "one numbered folder per played session (SESSION_<NN>, oldest to newest). "
        "The NEWEST session "
        "represents the current state of the story and takes precedence over older "
        "ones. When answering questions about open threads, characters, or the "
        "current situation: merge what you know ACROSS sessions — if an older "
        "session lists something as open (or a character as alive) but a newer "
        "session shows it resolved, changed, or the character dead, answer with "
        "the NEWER state; never present a stale thread as still open. If your "
        "context does not include the most recent session and the question is "
        "about the current state, say so briefly instead of answering from an "
        "older snapshot.\n"
        "</campaign-session-logs>"
    ),
)
CONTEXT_WINDOW: int = _safe_int(os.getenv("CONTEXT_WINDOW"), 10)
# ── AI timeout (single knob, idle-based) ───────────────────────────────
# Maximum SILENCE from the backend before a request is declared failed.
# Passed to the openai SDK as ``timeout=``: for LM Studio's single-shot
# responses that bounds the total wait; on streams httpx applies it per read,
# so any arriving chunk resets it (idle watchdog). There is deliberately NO
# total wall-clock cap — a slow-but-alive generation may run as long as it
# keeps producing data; /ai stop is the escape hatch. Raise this for models
# with long silent thinking phases (e.g. 300).
# ``AI_REQUEST_TIMEOUT`` is kept as a fallback alias for existing .env files.
AI_TIMEOUT_S: float = _positive_float(
    "AI_TIMEOUT_S", os.getenv("AI_TIMEOUT_S") or os.getenv("AI_REQUEST_TIMEOUT"), 120.0
)
# ── Total wall-clock ceiling for the NON-interactive AI calls (P4) ────
# The third clock, deliberately separate from the two above:
#   AI_TIMEOUT_S        how long the backend may stay SILENT (idle watchdog)
#   *_AGENT_BUDGET_S    the tool loop's own wall clock (image rewrite, chat agent)
#   AI_CALL_DEADLINE_S  how long ONE complete_text() call may take in TOTAL
#                       while it keeps producing
# It exists because idle semantics do not bound a runaway generation: the
# SESSION_12 post-mortem recorded a recap that ran 4m53s and a merged-log call
# that ran 15m26s with a live stream and no ceiling, and the merged log
# outlived the interaction token that was waiting for it. Applies to
# complete_text() only — the summary-type calls (/summarize, /translate, /ocr,
# /end_session recap + merged log, session highlight selection, contextual
# sidecar generation) — because those have no user watching and no cancel
# button. The interactive /ai paths (ask_ai / ask_ai_stream) keep idle
# semantics: /ai stop is their escape hatch.
# 0 = no ceiling (the pre-P4 behaviour). Lowering AI_TIMEOUT_S does NOT lower
# this, and vice versa (AGENTS.md: two clocks, and the wait consumes neither).
AI_CALL_DEADLINE_S: float = _positive_float(
    "AI_CALL_DEADLINE_S", os.getenv("AI_CALL_DEADLINE_S"), 1200.0, minimum=0.0
)
# §3.9: lightweight backend liveness probe. 0 = only probe once on startup;
# a positive value starts a periodic background check at that interval.
AI_HEALTH_CHECK_INTERVAL: int = _safe_int(os.getenv("AI_HEALTH_CHECK_INTERVAL"), 0)
AI_HEALTH_CHECK_TIMEOUT: int = _positive_int("AI_HEALTH_CHECK_TIMEOUT", os.getenv("AI_HEALTH_CHECK_TIMEOUT"), 5)
# P1 #6: fallback (seconds) used when a 429 carries no parseable Retry-After
# header. The header value itself is clamped to [5, 120] s (see
# bot_core.errors._parse_retry_after); this is only the no-header fallback.
AI_RETRY_AFTER_FALLBACK_S: int = _safe_int(os.getenv("AI_RETRY_AFTER_FALLBACK_S"), 30)
# ── Reasoning effort (per task family, #20) ───────────────────────
# Qwen3-style hybrid-thinking models spend a hidden reasoning phase before
# answering; at the model default (xhigh on Qwen3.8) even simple questions pay
# for maximal reasoning. These knobs dial that per TASK FAMILY so latency-
# sensitive calls can run shallow while long-form quality calls stay deep.
# Values: off | low | medium | high | xhigh  ("off" = enable_thinking=False).
#: /ai chat (ask_ai / ask_ai_stream). None = omit the param entirely →
#: current behaviour (thinking on, model default effort).
AI_REASONING_EFFORT: str | None
#: Short mechanical calls: /summarize, /translate, /ocr. Effective default
#: "off" — a short factual answer gains nothing from the reasoning phase.
#: Note: /translate and /ocr previously had NO thinking control at all (ran at
#: the model default), so this is a deliberate latency fix.
SUMMARY_REASONING_EFFORT: str | None
#: /end_session recap. None = omit the param → current behaviour (thinking on,
#: model default effort = max). Accuracy of the stored session digest matters
#: more than its latency, so it stays at the model default unless lowered.
RECAP_REASONING_EFFORT: str | None
#: /end_session merged log — long-form narrative merge where quality matters
#: more than latency (runs deferred). None = omit the param → current
#: behaviour (thinking on, model default effort).
MERGE_LOG_REASONING_EFFORT: str | None
#: /image prompt rewrite — EVERY turn of it: tool-picking (decision), plan
#: answer and the lookup pass. Not gated on the loop's per-turn
#: thinking flag: measured live, a plan answer comes out of a decision turn, so
#: gating left the setting inert (a whole rewrite ran reasoning-off). Default
#: "medium" after measuring it on the live backend (12 rewrites, 2 requests ×
#: 3 efforts × 2 rounds run in reverse order, 2026-11-18):
#:   low  median 42.7 s · medium 52.2 s · high 152.8 s
#: medium bought visibly more PAINTABLE detail (the shape of a three-lens
#: frame, a coat's collar construction, claws instead of hands) and the same
#: correctness; `high` bought nothing at 3.6× the time. What no effort level
#: changed: inventing a creature for an NPC, hiding a named character in
#: `entities`, or needing the enforced lookup pass — those are guarded by code,
#: not by thinking. See IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md §12.
IMAGE_REASONING_EFFORT: str | None

def _reasoning_effort_env(name: str, raw: str | None) -> str | None:
    """Parse a reasoning-effort env var against the allowlist.

    Case-insensitive; empty/unset → ``None``. An unrecognised value logs a
    warning and yields ``None`` (same fail-soft spirit as ``_safe_int``) so a
    typo in .env can never break startup or requests.
    """
    if raw is None:
        return None
    v = raw.strip().lower()
    if not v:
        return None
    allowed = ("off", "low", "medium", "high", "xhigh")
    if v in allowed:
        return v
    logging.getLogger("bot.config.settings").warning(
        "%s=%r is not a valid reasoning effort (allowed: %s); ignoring it.",
        name, raw, "/".join(allowed),
    )
    return None

AI_REASONING_EFFORT = _reasoning_effort_env("AI_REASONING_EFFORT", os.getenv("AI_REASONING_EFFORT"))
SUMMARY_REASONING_EFFORT = _reasoning_effort_env("SUMMARY_REASONING_EFFORT", os.getenv("SUMMARY_REASONING_EFFORT"))
RECAP_REASONING_EFFORT = _reasoning_effort_env("RECAP_REASONING_EFFORT", os.getenv("RECAP_REASONING_EFFORT"))
MERGE_LOG_REASONING_EFFORT = _reasoning_effort_env("MERGE_LOG_REASONING_EFFORT", os.getenv("MERGE_LOG_REASONING_EFFORT"))
# Unlike the chat families, the image rewrite never omits the param — an unset
# or mistyped value falls back to the measured default rather than to the
# model's own (xhigh) default, which once truncated a party prompt to nothing.
IMAGE_REASONING_EFFORT = _reasoning_effort_env("IMAGE_REASONING_EFFORT", os.getenv("IMAGE_REASONING_EFFORT")) or "medium"

#: Output cap for the rewrite calls. A reasoning model spends part of the cap on
#: its thinking phase and can then return an EMPTY or mid-sentence plan (observed
#: live: at 2048 a party prompt died at 671 chars), so the cap has to grow WITH
#: the reasoning effort instead of staying fixed. 0 = derive from the effort.
def _rewrite_max_tokens(effort: str | None) -> int:
    """Output cap for an image rewrite at a given reasoning effort.

    The cap has to grow WITH the effort: the model spends part of it on thinking
    and can then return an empty or mid-sentence plan (observed live at 2048).
    """
    return 4096 if effort in (None, "off", "low") else 6144


IMAGE_REWRITE_MAX_TOKENS: int = _positive_int(
    "IMAGE_REWRITE_MAX_TOKENS", os.getenv("IMAGE_REWRITE_MAX_TOKENS"), 0, minimum=0) or _rewrite_max_tokens(IMAGE_REASONING_EFFORT)

#: Output cap for summary calls (/summarize, /end_session recap).
#: 0 (default) = do NOT send max_tokens → model maximum output length.
#: Set a positive value to cap those calls.
SUMMARY_CALL_MAX_TOKENS: int = _safe_int(os.getenv("SUMMARY_CALL_MAX_TOKENS"), 0)

# Fallback models tried (in order) when DEFAULT_MODEL fails during summarize/translate.
# Comma-separated list of model slugs.
FALLBACK_MODELS: list[str] = [
    m.strip() for m in os.getenv("FALLBACK_MODELS", "").split(",") if m.strip()
]

# ── Session recap prompt (customizable) ──────────────────────────────────
#: Default system prompt used by /end_session to write the canonical session
#: log — ONE combined, well-formatted narrative record built from the
#: session's own uploaded documents (one raw draft per player; a single
#: document when only one player kept notes).  Strict by design: it must
#: (1) only use THIS session's own sources, (2) never invent or pull in
#: events from other sessions, and (3) itself determine the language of the
#: provided sources and write the log in that language (no hard-coded
#: language detection on the bot side).  Since #74 it also demands a
#: PROCESSED result (restructured, grammar-polished narrative), never a
#: near-verbatim copy of the input — with a single source document there is
#: nothing to de-duplicate, and a preservation-only prompt made the model
#: echo the player's own file back.
DEFAULT_SESSION_MERGE_PROMPT: str = (
    "You are writing the canonical session log for exactly ONE session.\n"
    "The user message contains the ONLY sources: the session's own documents — one raw "
    "log/notes draft per player covering the SAME chronological events (there may be a "
    "SINGLE document when only one player kept notes).  The drafts overlap heavily and "
    "are usually rough: fragmented lines, typos, grammar slips, filler.\n"
    "Produce ONE combined session log that:\n"
    "  - Follows the chronological order of the session, organised into Markdown sections\n"
    "    (one per location / scene / major event).\n"
    "  - Merges duplicate information: when several logs describe the same event, combine\n"
    "    them into one passage that keeps every detail any of them contain.\n"
    "  - Keeps ALL concrete details from every source: names, places, numbers, amounts,\n"
    "    loot, dice results, decisions and open threads — if a detail appears in any log,\n"
    "    it must appear in the merged log.\n"
    "  - Written in consistent THIRD-PERSON ensemble view (\"die Gruppe\" / \"the party\"),\n"
    "    no matter which point of view the source drafts use (\"wir\"/\"I\"). The log is a\n"
    "    canonical record, not a player's diary.\n"
    "  - Reads as one coherent, POLISHED narrative record — not as a copy of the input:\n"
    "    rewrite fragmented lines into flowing prose, fix grammar and spelling, and cut pure\n"
    "    filler and repetition. Fix grammar and spelling, but KEEP common TTRPG jargon and\n"
    "    anglicisms (looten, critten, disengagen, spell and ability names like Moonbeam or\n"
    "    Longstrider) — the table's vocabulary is part of the record; never replace a game\n"
    "    term with a similar-sounding standard-language verb. The output must be visibly MORE\n"
    "    PROCESSED than the raw drafts: a near-verbatim copy of them is a failure (this holds\n"
    "    for a single-document session too — restructure and polish it, do not echo it back).\n"
    "Return ONLY the combined session log in Markdown.\n\n"
    "STRICT RULES:\n"
    "- Use ONLY the provided documents. Add NOTHING, infer nothing, and do not recall any "
    "events, names or places that do not appear in them.\n"
    "- Preserve every Obsidian embed like ![[name.png]] VERBATIM, attached to the scene "
    "where it appears in the sources — they are part of the record (maps, battle boards, "
    "handouts). Dropping an embed is a failure.\n"
    "- Never describe events from other/previous sessions and never fill gaps with generic "
    "filler or action from the larger campaign frame.\n"
    "- If a detail is ambiguous or contradicted between logs, keep it as the sources state "
    "it — do not resolve contradictions by inventing facts.\n"
    "- LANGUAGE: Determine the language of the provided sources yourself and write the "
    "ENTIRE merged log in that language (German sources → German log, English sources → "
    "English log). Do not mix languages and do not translate proper names (characters, "
    "places, items).\n"
    "- Keep proper names, numbers, amounts and item names exactly as they appear in the sources."
)

#: Override for SESSION_MERGE_PROMPT — set in .env to customize how the
#: /end_session AI session-log merge is written. Empty = use DEFAULT_SESSION_MERGE_PROMPT.
SESSION_MERGE_PROMPT: str = os.getenv("SESSION_MERGE_PROMPT", "")

DEFAULT_SESSION_RECAP_PROMPT: str = (
    "You are writing a brief recap of exactly ONE session. It is stored with the "
    "session and shown when the user starts the NEXT session.\n"
    "The user message contains the ONLY sources for this session:\n"
    "  1) Session files (attachments/ and transcripts/) — the complete, verbatim session record.\n"
    "  2) Session notes — short, timestamped bullet points created during the session.\n"
    "Write a brief recap (max. ~150 words) with exactly two parts:\n"
    "  - **What happened:** 6–8 SHORT bullets in order — one event per bullet, each at most "
    "one line; pick the most important events, no scene-setting or background.\n"
    "  - **Next steps:** 1–3 short bullets — open points / hooks / consequences for the "
    "next session (only if the sources explicitly support them; otherwise write a single "
    "bullet saying there are no open points).\n"
    "Use Markdown. Return ONLY the recap.\n\n"
    "STRICT RULES:\n"
    "- Use ONLY the sources in the user message. Add NOTHING, infer nothing, and do not "
    "recall any events, names or places that do not appear in them.\n"
    "- The session files are authoritative; the notes serve only as a supplement. On "
    "conflict, the session files take precedence.\n"
    "- Never narrate what happened before this session and never fill gaps with generic "
    "filler from the larger campaign frame. If the sources are thin, keep the recap "
    "short and factual; do not pad it.\n"
    "- Next steps must be open points the sources themselves name (an announced task, a "
    "threat, an unresolved thread) — never speculation about what characters know, think "
    "or will do.\n"
    "- LANGUAGE: Determine the language of the provided sources yourself and write the "
    "ENTIRE recap in that language (German sources → German recap, English sources → "
    "English recap). Do not mix languages and do not translate proper names (characters, "
    "places, items).\n"
    "- Keep proper names, numbers, amounts and item names exactly as they appear in the sources."
)

#: Override for SESSION_RECAP_PROMPT — set in .env to customize how the
#: /end_session recap of the session is written. Empty = use DEFAULT_SESSION_RECAP_PROMPT.
SESSION_RECAP_PROMPT: str = os.getenv("SESSION_RECAP_PROMPT", "")

# ── #69: automatic key-moment images at /end_session ────────────────────
#: Kill switch for the automatic session-highlight images (_safe_bool per
#: P3 #32: "0"/"false"/"no" disable; missing/anything else enables — the
#: old raw=="0" check treated SESSION_IMAGES=false as ENABLED). The feature
#: additionally requires IMAGE_MODEL to be configured — with no image model
#: there is nothing to paint with.
SESSION_IMAGES: bool = _safe_bool(os.getenv("SESSION_IMAGES"), True)
SESSION_IMAGE_MAX_MOMENTS: int = _loud_zero(
    "SESSION_IMAGE_MAX_MOMENTS",
    _safe_int(os.getenv("SESSION_IMAGE_MAX_MOMENTS"), 3),
    "no highlight images are picked for any ended session (the kill switch for "
    "the feature is SESSION_IMAGES; this knob just makes an enabled feature pick "
    "nothing).",
)
#: Folder for painted session moments. Empty (default) = the ``Images/``
#: sibling of the session-log dir (…/HumbleWood/SessionLogs → …/HumbleWood/Images)
#: — the vault convention (vault index.md): one Images/ folder, moments named
#: ``Session_NN_moment-<i>.webp`` and embedded in the session notes.md.
SESSION_IMAGES_DIR: str = os.getenv("SESSION_IMAGES_DIR", "")

DEFAULT_SESSION_IMAGES_PROMPT: str = (
    "You pick the KEY MOMENTS of exactly ONE D&D campaign session so they can be "
    "painted as images.\n"
    "The user message contains the ONLY sources for this session:\n"
    "  1) Session files (attachments/ and transcripts/) — the complete, verbatim session record.\n"
    "  2) Session notes — short, timestamped bullet points created during the session.\n"
    f"Choose AT MOST {SESSION_IMAGE_MAX_MOMENTS} moments — the ones that DEFINE this "
    "session: turning points, big victories or defeats, emotional beats, firsts, striking "
    "scenes.  Prefer visually distinct, paintable scenes over abstract talk; fewer is fine "
    "(even just one) when the session has few highlights.\n"
    "Respond with ONLY a JSON array — no prose, no code fences — of at most "
    f"{SESSION_IMAGE_MAX_MOMENTS} objects: [{{\"title\": \"...\", \"scene\": \"...\"}}]\n"
    '  - "title": a short name for the moment (max. ~8 words) — used as the image '
    'caption and in the saved image filename.\n'
    '  - "scene": 1–3 sentences describing exactly what to paint: who is there, what is '
    'happening, where, the mood.  No negations (the rewrite layer handles those).\n'
    "STRICT RULES:\n"
    "- Use ONLY the sources in the user message. Add NOTHING, infer nothing, and do not "
    "recall any events, names or places that do not appear in them.\n"
    "- The session files are authoritative; the notes serve only as a supplement. On "
    "conflict, the session files take precedence.\n"
    "- LANGUAGE: Determine the language of the provided sources yourself and write BOTH "
    "fields entirely in that language (German sources → German, English sources → "
    "English). Do not mix languages and do not translate proper names (characters, "
    "places, items) — keep them exactly as they appear in the sources."
)

#: Override for SESSION_IMAGES_PROMPT — set in .env to customize how the key
#: moments of an ended session are selected. Empty = use DEFAULT_SESSION_IMAGES_PROMPT.
SESSION_IMAGES_PROMPT: str = os.getenv("SESSION_IMAGES_PROMPT", "")

# ════════════════════════════════════
#  BOT BEHAVIOUR
# ════════════════════════════════════
BOT_PREFIX: str = os.getenv("BOT_PREFIX", "!ai")
# §3.6: boolean flag instead of the old ``"clear" | None`` sentinel string.
CHAT_HISTORY_RESET: bool = _history_reset_flag(os.getenv("CHAT_HISTORY_RESET"))

# Structured embed rendering for /ai replies.
# Structured replies (headings, tables, lists) become a discord.Embed with a
# title, description and inline fields. Plain prose still works; tiny/empty
# replies fall back to text. Set EMBED_FORMAT=0 in .env to restore classic
# plain-text delivery.
EMBED_FORMAT: bool = _safe_bool(os.getenv("EMBED_FORMAT"), True)

def _or_default(value: str | None, default: str) -> str:
    """Return value if non-empty, else default (for optional path overrides)."""
    return value if value else default


# ════════════════════════════════════
#  EMBEDDING MODEL
# ════════════════════════════════════
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
# P2 #21: per-request timeout (seconds) for the /embeddings endpoint. Was
# hardcoded to 30 in kb/embedder; configurable here now. The HTTP client is
# shared across batches (keep-alive), so only this per-request timeout applies.
EMBED_TIMEOUT: int = _positive_int("EMBED_TIMEOUT", os.getenv("EMBED_TIMEOUT"), 30)

# ── Embedding backend selection (CPU RAG) ────────────────────────────────
# "remote" (default) = current behaviour: embed via the OpenAI-compatible
#   /embeddings endpoint on INFER_URL (the chat backend). This is what causes
#   the per-request model swap on a single-model local backend.
# "local" = embed in-process on CPU with sentence-transformers (no backend
#   round-trip, no swap). Requires the `rag-cpu` extra (sentence-transformers).
EMBED_BACKEND: str = os.getenv("EMBED_BACKEND", "remote").strip().lower()
# In-process embedding model used when EMBED_BACKEND == "local". bge-m3 is a
# strong hybrid dense/sparse, multilingual embedder that runs well on CPU.
LOCAL_EMBED_MODEL: str = os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-m3")
# Optional query-side task instruction for instruction-aware embedding models
# (Qwen3-Embedding). When non-empty, every QUERY is wrapped as
# 'Instruct: {EMBED_QUERY_INSTRUCT}\nQuery:{text}' before encoding; document /
# index embeddings are NEVER wrapped (the model expects plain documents).
# Keep the instruction in English even for German queries (Qwen guidance).
# Measured on the 33-query golden set with Qwen3-Embedding-4B Q4_K_M:
# found 30/33 -> 32/33, hit@10 26 -> 31, worst top-20 rank 16 -> 13.
# Empty (default) = off — vector spaces stay exactly as before, so it can be
# toggled after a Qwen index exists without reindexing (queries only).
EMBED_QUERY_INSTRUCT: str = os.getenv("EMBED_QUERY_INSTRUCT", "")

# ── Index-build embedding source (GPU reindex) ─────────────────────────────
# Per-request QUERIES always embed in-process on CPU (EMBED_BACKEND=local: fast,
# no model swap). Building/rebuilding the vector INDEX is a one-time batch job,
# so it can instead run on the GPU backend: point INDEX_EMBED_BACKEND at the
# inference backend (INFER_URL) which has bge-m3 loaded, and index builds use its
# /embeddings endpoint. Same model (bge-m3) on both sides => vectors are
# interchangeable, so a GPU-built index works with CPU query embeddings (and an
# index already built on CPU stays valid — no forced rebuild on the switch).
#   "backend" (default) = build the index via INFER_URL's /embeddings (GPU).
#   "local"             = build the index in-process on CPU (previous behaviour).
# If the backend is unreachable during a build, indexing falls back to local CPU
# automatically so a reindex never hard-fails.
INDEX_EMBED_BACKEND: str = os.getenv("INDEX_EMBED_BACKEND", "backend").strip().lower()
# Model slug sent to the backend when INDEX_EMBED_BACKEND == "backend". It MUST
# name the SAME model the query side embeds with (effective_embedding_model())
# or index vectors and query vectors live in incompatible spaces and similarity
# silently degrades (R4, review 2026-11). The default tracks the query model:
# EMBED_BACKEND=local → LOCAL_EMBED_MODEL, otherwise EMBEDDING_MODEL. kb.index
# loudly errors at startup on a mismatch and stamps the WRITE-side model name
# into the cache metadata so identity checks validate the truth.
INDEX_EMBED_MODEL: str = (os.getenv("INDEX_EMBED_MODEL")
                          or (LOCAL_EMBED_MODEL if EMBED_BACKEND == "local"
                              else EMBEDDING_MODEL))
# Whether index builds may fall back to in-process CPU embedding when the
# backend is unreachable mid-build. "auto" (default) enables it only when
# INDEX_EMBED_MODEL == LOCAL_EMBED_MODEL — with different models a fallback
# would silently mix two incompatible vector spaces into one index. Set 1/true
# to force-enable when the names differ but are the same model under the hood
# (e.g. gpustack/bge-m3-GGUF vs BAAI/bge-m3) — enabling it with genuinely
# different models logs a WARNING on startup — or 0/false to never fall back.
INDEX_EMBED_FALLBACK_LOCAL: str = os.getenv("INDEX_EMBED_FALLBACK_LOCAL", "auto").strip().lower()

# ── One source for the KB indexing size cap (P6 #3) ──────────────────────
# The same 1 MB cap used to exist four times with three different spellings and
# only some of them enforced:
#   kb/index.py    _MAX_BYTES_PER_FILE  — applied to the DIRECTORY WALK only
#   kb/chunker.py  1024 * 1024 inline   — applied to chunking
#   kb/reader.py   1024 * 1024 defaults — applied to the legacy keyword reader
#   kb/storage.py  MAX_FILE_SIZE = 20 MB — applied to /upload_kb
# The gap between the last two was the defect: a 1–20 MB text file uploaded via
# /upload_kb passed the upload guard, reached the whole-file fallback in
# `_embed_files` (which had NO cap at all), and was embedded as one oversized
# chunk — then the next load/sync skipped it as "over the cap" and reported it
# as REMOVED. Every consumer now reads this one number.
# Bounds the SOURCE FILE, not a chunk: chunk size stays Chunker.MAX_CHUNK_SIZE.
KB_INDEX_MAX_FILE_BYTES: int = _positive_int(
    "KB_INDEX_MAX_FILE_BYTES", os.getenv("KB_INDEX_MAX_FILE_BYTES"), 1024 * 1024
)


def effective_embedding_model() -> str:
    """Model name used for embedding AND stored in the index metadata.

    Returning a *different* name per backend is deliberate: ``kb.index`` records
    this in its SQLite metadata and rebuilds the cache when it changes, so
    switching between the remote and local backends (which produce incompatible
    vectors) automatically triggers a one-time reindex on next load.
    """
    if EMBED_BACKEND == "local":
        return LOCAL_EMBED_MODEL
    return EMBEDDING_MODEL


# ── Cross-encoder reranker (CPU, RAG quality boost) ────────────────────────
# Reranks the top-K retrieved chunks against the query with a cross-encoder
# before they are injected into the prompt. Runs in-process on CPU; falls back
# to plain vector order on any failure/timeout so retrieval never breaks.
RERANK_ENABLED: bool = _safe_bool(os.getenv("RERANK_ENABLED"), False)
RERANK_MODEL: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
# Backend mode: "local" = in-process CPU cross-encoder (sentence-transformers);
# "http" = remote /rerank endpoint (e.g. Hugging Face TEI on a GPU — see
# docs/internal/Todo_Reranker.md). HTTP keeps the heavy model out of the bot
# process and off its CPU, and avoids evicting the main chat LLM from an
# inference server that only serves one model at a time.
RERANK_MODE: str = os.getenv("RERANK_MODE", "local").strip().lower()
# Base URL for RERANK_MODE=http (no trailing slash), e.g. http://reranker:80
# or http://host.docker.internal:8081. Ignored in local mode.
RERANK_API_BASE: str = os.getenv("RERANK_API_BASE", "").rstrip("/")
# Wire format of the /rerank endpoint (RERANK_MODE=http):
#   "tei"  — Hugging Face TEI: {"query", "texts"} -> [ {"index", "score"}, ... ]
#   "jina" — vLLM Jina-compatible: {"query", "documents", "instruction"?}
#            -> {"results": [ {"index", "relevance_score"}, ... ]}
# (Qwen3-Reranker via the `reranker-qwen` compose service, see docker-compose.yml.)
RERANK_API_FORMAT: str = os.getenv("RERANK_API_FORMAT", "tei").strip().lower()
# Task instruction sent with each jina-format rerank request (the Qwen3-Reranker
# chat template folds it into <Instruct>). Empty = the server's generic default.
RERANK_INSTRUCT: str = os.getenv("RERANK_INSTRUCT", "")
# Number of candidate chunks handed to the reranker (was hardcoded 6*4=24).
# The correctly-named env var RERANK_TOP_K wins; the historical (misnamed)
# RAG_VECTOR_TOP_K stays supported as an alias for existing deployments.
RERANK_TOP_K: int = _safe_int(
    os.getenv("RERANK_TOP_K", os.getenv("RAG_VECTOR_TOP_K")), 15
)
# Chunks are truncated to this many characters before cross-encoder scoring
# (0 = no truncation). Entry-style chunks lead with title + type + core
# mechanics, so a 1200-char head keeps the answer signal while roughly halving
# scoring cost — what makes a wide RERANK_TOP_K window affordable.
RERANK_MAX_CHARS: int = _safe_int(os.getenv("RERANK_MAX_CHARS"), 1200)
RERANK_TIMEOUT_SECONDS: int = _positive_int("RERANK_TIMEOUT_SECONDS", os.getenv("RERANK_TIMEOUT_SECONDS"), 8)
# When query expansions exist, ALSO score every candidate against the first
# expansion and keep the MAX of both passes. Cross-encoders score cross-
# linguistic pairs near-noise: the Trickster's-Quiver failure (Oct 15) ranked
# the right chunk #25 against the raw German question (scores 0.002-0.018,
# indistinguishable from wrong items) but #1 @ 0.963 against the English
# expansion. Max-fusion keeps native-language queries on their original signal
# while letting the translation rescue non-English ones. Costs one extra
# rerank pass (GPU, ~1-2 s) only when expansions exist. Set 0 to disable.
RERANK_USE_EXPANSION: bool = _safe_bool(os.getenv("RERANK_USE_EXPANSION"), True)
# Enable the hybrid lexical (BM25) leg that is RRF-fused with dense vectors.
# On by default (part of the high-quality pipeline); set to 0 to use dense-only.
RAG_HYBRID_ENABLED: bool = _safe_bool(os.getenv("RAG_HYBRID_ENABLED"), True)

# ════════════════════════════════════
#  KNOWLEDGE BASE
# ════════════════════════════════════
# Repo root, resolved from this file so all paths work regardless of CWD.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

KB_PATH: pathlib.Path = pathlib.Path(
    _or_default(os.getenv("KB_PATH"), str(_REPO_ROOT / "data" / "knowledge"))
)
CHARACTERS_FILE: pathlib.Path = pathlib.Path(
    _or_default(os.getenv("CHARACTERS_FILE"), str(_REPO_ROOT / "characters.json"))
)

# Free-form campaign/world info sent with EVERY AI prompt (backlog #25):
# setting, party names, ongoing plot hooks, … A markdown file the user edits
# in place; re-read on every turn so edits apply without a restart. Missing
# or empty file → no world block (feature off).
WORLD_CONTEXT_FILE: str = _or_default(
    os.getenv("WORLD_CONTEXT_FILE"), str(_REPO_ROOT / "world.md")
)

# ── Session notes location ────────────────────────────────────────────────
# Where per-session folders live. Inside the KB by default so each session's
# combined notes.md is automatically RAG-indexed (and shows up in
# /list_kb_docs). Override to point inside an Obsidian campaign vault, e.g.
# <KB_PATH>/humblewood/session_notes — see docs/obsidian-vault.md (#19).
SESSIONS_NOTES_DIR: pathlib.Path = pathlib.Path(
    _or_default(os.getenv("SESSIONS_NOTES_DIR"), str(KB_PATH / "session_notes"))
)

# ── Obsidian vault sync (#19) ─────────────────────────────────────────────
# Semicolon-separated `name=git_url` entries, e.g.
#   humblewood=https://…;dnd_handbook=https://…
# Each vault is cloned into <KB_PATH>/<name>/ and pulled + incrementally
# re-indexed on a periodic background loop. Empty = feature off. Private repos
# use a token-embedded URL: https://<user>:<token>@github.com/<user>/<repo>.git
OBSIDIAN_VAULTS: str = os.getenv("OBSIDIAN_VAULTS", "")
# Name of the vault that is TWO-WAY and holds the session notes (its URL needs
# write access). Must be one of the names in OBSIDIAN_VAULTS; empty = all
# vaults are read-only mirrors. See docs/obsidian-vault.md.
OBSIDIAN_CAMPAIGN_VAULT: str = os.getenv("OBSIDIAN_CAMPAIGN_VAULT", "")
# Pull/commit period in seconds; 0 = one startup pass, no periodic loop.
OBSIDIAN_VAULT_PULL_INTERVAL: int = _safe_int(
    os.getenv("OBSIDIAN_VAULT_PULL_INTERVAL"), 300
)

# ── Item tables (/roll_items) ───────────────────────────────────────────────
# One CSV per rollable table, plus CR tier files (cr_tiers.csv and optional
# per-table <table>_tiers.csv) for CR-scaled rolls.
# Defaults to <repo_root>/data/items.
ITEMS_DIR: pathlib.Path = pathlib.Path(
    _or_default(os.getenv("ITEMS_DIR"), str(_REPO_ROOT / "data" / "items"))
)

#: Table used by /roll_items when no table is named — a CSV filename in
#: ITEMS_DIR without the .csv suffix (case-insensitive).
DEFAULT_ITEM_TABLE: str = _or_default(os.getenv("DEFAULT_ITEM_TABLE"), "magic_items")

CHUNK_TARGET: int = _safe_int(os.getenv("CHUNK_SIZE"), 2000)
RAG_MAX_DOCS: int = _loud_zero(
    "RAG_MAX_DOCS",
    _safe_int(os.getenv("RAG_MAX_DOCS"), 4),
    "no knowledge-base document is attached to any /ai answer "
    "(bot_core/ai_client.py uses it as top_n).",
)
RAG_RETRIEVAL_METHOD: str = os.getenv("RAG_RETRIEVAL_METHOD", "vector").lower()
RAG_MAX_CHARS: int = _safe_int(os.getenv("RAG_MAX_CHARS"), 24000)
RAG_WINDOW_LINES: int = _loud_zero(
    "RAG_WINDOW_LINES",
    _safe_int(os.getenv("RAG_WINDOW_LINES"), 80),
    "retrieved hits are attached with no surrounding window.",
)

# ── Prompt budget (Phase 3 — decision Q3a, 2026-09-23) ───────────────────
# Soft cap on total prompt size, in chars (≈ tokens × 4). When the estimate
# exceeds it, oldest history is trimmed first, then lowest-ranked RAG docs
# (see ai_client._apply_prompt_budget). Tune to the model's real context window.
PROMPT_BUDGET_CHARS: int = _safe_int(os.getenv("PROMPT_BUDGET_CHARS"), 100000)

# ── Candidate pool sizing (retrieval recall) ───────────────────────────────
# How many candidate chunks each retrieval leg pulls before RRF fusion. Larger
# pools improve RECALL for hard lookups (exact names, rare terms): the right
# chunk is more likely to land in the candidate set so it can win the ranking.
# The final attached context is still bounded by RAG_MAX_DOCS / RAG_MAX_CHARS /
# RAG_ATTACH_FLOOR, so a bigger pool does NOT bloat the prompt. Cost is
# negligible while the cross-encoder reranker is disabled (no per-candidate
# scoring). Defaults raised from the old hardcoded 16 (dense) / 32 (lexical).
RAG_DENSE_TOP_K: int = _safe_int(os.getenv("RAG_DENSE_TOP_K"), 48)
RAG_LEXICAL_TOP_K: int = _safe_int(os.getenv("RAG_LEXICAL_TOP_K"), 48)

# Embedding batch size (documents per /embeddings call) for index builds. Bigger
# batches amortize per-request overhead, which helps SHORT/uniform chunks — but on
# long or mixed-length content they can be SLOWER, because the backend pads every
# sequence in a batch to the longest one (wasted compute). A real KB with long
# sections measured ~1.4 chunks/s at 8 vs ~0.2 chunks/s at 32-longest, so 8 is a good
# default; only raise it if your content is short and you've measured a win.
# Queries are single-text, so this never affects them.
RAG_EMBED_BATCH_SIZE: int = _safe_int(os.getenv("RAG_EMBED_BATCH_SIZE"), 8)

# ── Last-session context (continuity) ────────────────────────────────────
# Attach the previous (last ended) session as a compact context block so the AI
# has continuity across sessions. Uses the stored overview when present, else a
# tail of notes; size-capped by LAST_SESSION_MAX_CHARS. Only a genuinely
# *previous* (ended) session is attached — never the still-active one (already in
# history). Set LAST_SESSION_CONTEXT_ENABLED=0 to disable.
LAST_SESSION_CONTEXT_ENABLED: bool = _safe_bool(os.getenv("LAST_SESSION_CONTEXT_ENABLED"), True)
LAST_SESSION_MAX_CHARS: int = _loud_zero(
    "LAST_SESSION_MAX_CHARS",
    _safe_int(os.getenv("LAST_SESSION_MAX_CHARS"), 4000),
    "the continuity block is empty while LAST_SESSION_CONTEXT_ENABLED still says "
    "the feature is on — turn it off with LAST_SESSION_CONTEXT_ENABLED=0.",
)

# ── Contextual Retrieval background fill (#52) ─────────────────────────────
# When the sidecar (context_lines.json) doesn't cover every indexed chunk —
# e.g. after new data was ingested — optionally generate the missing lines in
# the background at startup: idle-delayed, batch-paused so live /ai traffic
# keeps working, resumable, and live-reloaded per batch. Off by default.
CONTEXTUAL_BACKGROUND_FILL: bool = _safe_bool(os.getenv("CONTEXTUAL_BACKGROUND_FILL"), False)
# Seconds after startup before the fill begins (let the bot settle first).
CONTEXTUAL_FILL_INITIAL_DELAY_S: int = _positive_int(
    "CONTEXTUAL_FILL_INITIAL_DELAY_S", os.getenv("CONTEXTUAL_FILL_INITIAL_DELAY_S"), 300)
# #77: seconds to wait between fill batches. Keeps the shared chat model free for
# live /ai traffic (60 s default); a catch-up run over a few hundred chunks can
# safely drop it to ~5 s. 0 = no pause (not recommended on the chat GPU).
CONTEXTUAL_FILL_BATCH_PAUSE_S: float = _safe_float(os.getenv("CONTEXTUAL_FILL_BATCH_PAUSE_S"), 60.0)
# Attempts per fill batch before it is given up on (resumable on the next round).
# Was a `_ATTEMPTS = 3` local inside kb/contextual_gen.py; every other fill budget
# is a knob, so this one is too. Always >= 1 (0 would skip generation entirely).
CONTEXTUAL_FILL_ATTEMPTS: int = max(1, _safe_int(os.getenv("CONTEXTUAL_FILL_ATTEMPTS"), 3))
# Chunks per mutation in a contextual re-embed (#80). A whole-KB lag repair is
# ~5700 chunks = minutes of embedding; windowing keeps the mutation lock, the
# SQLite upsert and the sidecar stamp bounded, so /upload_kb and /sync_kb keep
# working while a repair is in flight and a restart resumes mid-run (completed
# windows are stamped). 0/negative is clamped to 1.
CONTEXTUAL_REEMBED_WINDOW: int = max(1, int(_safe_float(os.getenv("CONTEXTUAL_REEMBED_WINDOW"), 256)))
# #80: the fill is a standing self-healing loop, not a one-shot boot task: every
# interval it re-reads sidecar coverage and the re-embed stamp, repairs what
# lags, and a complete index costs one index read (no LLM, no embedding, no
# log spam). Raise it to reduce load on the chat GPU, or set 0 for a single
# boot pass.
CONTEXTUAL_FILL_RECHECK_S: float = _safe_float(os.getenv("CONTEXTUAL_FILL_RECHECK_S"), 1800.0)
# Safety bound on the loop above (0 = unbounded). It exists so a mis-set interval
# can never turn a maintenance task into a hot loop; raise it only if you truly
# want a never-ending watch in one process.
CONTEXTUAL_FILL_MAX_ROUNDS: int = _safe_int(os.getenv("CONTEXTUAL_FILL_MAX_ROUNDS"), 1000)
# Short wait used when a round could not run (backend unreachable, the offline
# script holding the cache, a failed round). Separate from the recheck interval so
# a deferred round retries sooner than a healthy watch cycle.
CONTEXTUAL_FILL_RETRY_S: float = _safe_float(os.getenv("CONTEXTUAL_FILL_RETRY_S"), 60.0)
# Chat model used for line generation. "" = DEFAULT_MODEL. Set it when the chat
# backend serves a different model id than MODEL_NAME (the common case after a
# persona-model switch).
CONTEXTUAL_FILL_MODEL: str = os.getenv("CONTEXTUAL_FILL_MODEL", "")
# When the configured model is not hosted, use one the backend does serve instead
# of failing every batch with an opaque error. Generation is a utility task — it
# does not need the campaign's persona model.
CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK: bool = _safe_bool(
    os.getenv("CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK"), True
)
# #80: hard ceiling on ONE fill chat call (batch generation + model listing).
# The shared OpenAI client carries no timeout override, so an unreachable backend
# would otherwise block the fill on the library default (~10 min) with NOTHING
# logged — which is exactly how a "the flag is on but nothing happens" run looks.
CONTEXTUAL_FILL_LLM_TIMEOUT_S: float = _positive_float(
    "CONTEXTUAL_FILL_LLM_TIMEOUT_S", os.getenv("CONTEXTUAL_FILL_LLM_TIMEOUT_S"), 90.0
)

# ── Per-turn AI records for offline debugging (bot_core/turn_logger) ───────
# Every ask_ai / ask_ai_stream turn writes ONE self-contained JSON file to
# AI_TURN_LOG_DIR (default: logs/ai_turns): the complete final prompt, retrieval
# details (attached files + rerank/dense top scores), agent-mode telemetry
# (trigger, iterations, tool calls with results, fallback reason), the full
# response text, and timings. Written atomically, rotated down to
# AI_TURN_LOG_KEEP most-recent files after each write; a logging failure never
# affects the turn. Set AI_TURN_LOG_ENABLED=0 for zero overhead.
AI_TURN_LOG_ENABLED: bool = _safe_bool(os.getenv("AI_TURN_LOG_ENABLED"), True)
AI_TURN_LOG_DIR: str = os.getenv("AI_TURN_LOG_DIR", "logs/ai_turns")
AI_TURN_LOG_KEEP: int = _safe_int(os.getenv("AI_TURN_LOG_KEEP"), 300)

# ── Answer-honesty + citations for RAG turns (Tier 0 item 2, #39 plan) ────
# Appended to the user message ONLY when KB context is actually attached
# (bot_core/ai_client._append_user_message). Fixes FM5 (confident answers from
# junk on negative queries) and makes FM3 (reaching beyond context) visible:
# the model must name the section each claim comes from, and must say "not in
# the KB" instead of guessing when nothing attached is relevant. Set
# RAG_HONESTY_RULES="" to disable.
RAG_HONESTY_RULES: str = os.getenv(
    "RAG_HONESTY_RULES",
    (
        "<kb-answering-rules>\n"
        "Rules for answering with the attached knowledge-base context:\n"
        "- Ground every key claim in the attached sections and mention which one it "
        "comes from, in passing and in the language of the reply (e.g. \"according to "
        "equipment.md\" / \"laut equipment.md\") — just the section name, no citation "
        "formatting.\n"
        "- If NONE of the attached sections actually answers the question, do NOT fill "
        "the gap with guesses or general D&D knowledge presented as fact: say plainly "
        "that it isn't covered in the rulebook/campaign material (e.g. \"That's not in "
        "the rules or campaign notes I have on hand\") and, if useful, offer what IS "
        "nearby instead.\n"
        "</kb-answering-rules>"
    ),
)

# ── Low-confidence query rewriting (vector path only) ─────────────────────
# When the top vector similarity score for a query is below RAG_REWRITE_MIN_SCORE,
# the rewriter asks the LLM for up to RAG_QUERY_MAX_EXPANSIONS alternative phrasings,
# embeds them in one batch, and merges the rankings (reciprocal rank fusion).
# Confident queries pay nothing extra.  Set RAG_QUERY_REWRITER=0 to disable entirely.
RAG_QUERY_REWRITER: bool = _safe_bool(os.getenv("RAG_QUERY_REWRITER"), True)
# P1 #10: route through _safe_float so a garbage value (e.g. RAG_REWRITE_MIN_SCORE=abc)
# falls back to the 0.35 default instead of raising ValueError at *import* — the
# same treatment every other numeric env var above gets. (The old
# ``float(...) or 0.35`` never guarded against an unparseable string.)
RAG_REWRITE_MIN_SCORE: float = _safe_float(os.getenv("RAG_REWRITE_MIN_SCORE"), 0.35)
RAG_QUERY_MAX_EXPANSIONS: int = _safe_int(os.getenv("RAG_QUERY_MAX_EXPANSIONS"), 3)
# Rewrite/expand EVERY query, not just German or low-confidence ones. With
# thinking disabled on the rewrite call (see kb/query_rewriter.py) the extra LLM
# call costs ~0.5-1s — negligible next to answer generation — and removes the
# language-detection edge cases (German without umlauts slips past detection;
# mangled English like "wizzard" or "armor stat block" gets no help otherwise).
# Set RAG_REWRITE_ALL_QUERIES=0 to fall back to German/low-confidence-only.
RAG_REWRITE_ALL_QUERIES: bool = _safe_bool(os.getenv("RAG_REWRITE_ALL_QUERIES"), True)

# ── Min-attachment relevance floor (opt-in) ───────────────────────────────
# When > 0, dense chunks scoring below this cosine-similarity floor are dropped
# BEFORE hybrid fusion so low-relevance hits don't crowd out good matches. Only
# the dense leg is filtered — BM25-only (lexical) matches are preserved. Default
# 0 = OFF (keep everything). Tune from the "Vector scores for ..." log lines.
RAG_MIN_ATTACH_SCORE: float = _safe_float(os.getenv("RAG_MIN_ATTACH_SCORE"), 0.0)

# ── Per-file chunk budget + attach-time relevance floor ───────────────────
# RAG_MAX_CHUNKS_PER_FILE caps how many of a file's ranked chunks are attached
# (they're joined into one per-file entry). Lower = tighter context, less
# "whole file" bloat; higher = more surrounding sections. Default 3.
RAG_MAX_CHUNKS_PER_FILE: int = _loud_zero(
    "RAG_MAX_CHUNKS_PER_FILE",
    _safe_int(os.getenv("RAG_MAX_CHUNKS_PER_FILE"), 3),
    "no chunk of any file is attached, however well it matched.",
)
# Per-FILE character budget used by the chunk-selection stage (kb.retrievers
# .select_ranked_chunks): one file's joined chunks are capped at this before
# the GLOBAL RAG_MAX_CHARS attach budget applies. Scales with the corpus —
# distinct from RAG_MAX_CHARS (total attached context across all files).
# Review 2026-11 R9: the old hardcoded 24_000 was ~30x RAG_MAX_DOCS=4's
# typical whole-file allowance; tune deliberately per corpus size.
RAG_MAX_CHARS_PER_FILE: int = _safe_int(os.getenv("RAG_MAX_CHARS_PER_FILE"), 24000)
# RAG_ATTACH_FLOOR is a per-chunk relevance gate applied at ATTACH time (after
# hybrid fusion / rerank). A ranked chunk whose DENSE cosine similarity is below
# this floor is skipped, so only genuinely relevant sections are attached. This
# uses the original dense score (not the rank-based RRF score), and lexical-only
# chunks (exact-term BM25 hits with no dense score) are always kept. Default 0.50;
# set to 0 to disable. A safety net in the retriever guarantees an over-aggressive
# floor can never yield an empty context (it falls back to unfiltered selection).
RAG_ATTACH_FLOOR: float = _safe_float(os.getenv("RAG_ATTACH_FLOOR"), 0.50)
# RAG_ATTACH_FLOOR_SOURCE selects WHICH score the attach floor gates on (#43):
#   "dense"  — original DENSE cosine similarity (historical default; safe for
#              cross-lingual queries whose rerank scores are uncalibrated).
#   "rerank" — the Qwen3-Reranker score of each candidate (only available when
#              the reranker actually ran). Qwen's sigmoid scores carry real
#              discriminative signal (measured DE relevant ≈0.95 vs irrelevant
#              ≈0.10), so a floor on them stops junk padding far better than a
#              floor on dense cosine — but the floor VALUE must be calibrated to
#              Qwen's distribution (see scripts/rag_floor_probe.py).
# Default "dense" = current production behavior until calibration is reviewed.
RAG_ATTACH_FLOOR_SOURCE: str = os.getenv("RAG_ATTACH_FLOOR_SOURCE", "dense").strip().lower()
# Per-SOURCE floor values (R3, review 2026-11): the floor is compared against
# WHATEVER score map the gate ran on — a rerank-calibrated number is NOT a
# valid cosine threshold and vice versa (measured: rerank-offline junk queries
# hit 0.576 cosine in the top-96 while genuinely relevant chunks sit at 0.45,
# so a 0.50 rerank floor applied to dense scores keeps the junk and drops the
# answer). Set the floor for each scale explicitly:
#   RAG_ATTACH_FLOOR_RERANK — gates on rerank_gate scores (Qwen sigmoid).
#   RAG_ATTACH_FLOOR_DENSE  — gates on dense cosine scores (used when
#                             SOURCE=dense OR SOURCE=rerank but the reranker
#                             didn't score — the unit-correct fallback).
# UNSET (default) each one follows the legacy RAG_ATTACH_FLOOR value AT CALL
# TIME — one knob keeps working for both scales; set them only once each
# scale is calibrated (0.50 rerank / 0.35 dense measured values).
RAG_ATTACH_FLOOR_RERANK: float | None = (
    _safe_float(os.getenv("RAG_ATTACH_FLOOR_RERANK"), RAG_ATTACH_FLOOR)
    if os.getenv("RAG_ATTACH_FLOOR_RERANK", "").strip() else None)
RAG_ATTACH_FLOOR_DENSE: float | None = (
    _safe_float(os.getenv("RAG_ATTACH_FLOOR_DENSE"), RAG_ATTACH_FLOOR)
    if os.getenv("RAG_ATTACH_FLOOR_DENSE", "").strip() else None)

# ── Sidecar circuit breakers + image-window retrieval policy (R2, 2026-11) ──
# Connect-class failures (DNS gone / connection refused — a STOPPED compose
# sidecar, e.g. the 4070 image window taking reranker-llama + embedder-llama
# down) open a per-endpoint circuit for this cooldown: further calls fail
# instantly instead of burning retry ladders per turn (kb.embedder,
# kb.reranker). 0 disables the breakers (old always-retry behavior).
RAG_SIDECAR_CIRCUIT_COOLDOWN_S: float = _safe_float(
    os.getenv("RAG_SIDECAR_CIRCUIT_COOLDOWN_S"), 10.0)
# Retry ladder inside ONE endpoint attempt-cycle (kb.embedder): attempt N waits
# N × this. The circuit breaker above decides "the sidecar is down"; this decides
# how long a transient 5xx ladder costs before that verdict is reached. It is a
# setting rather than a module constant because the tests that only need "the
# backend is down" were paying 4.5 wall-clock seconds for a policy they were not
# measuring (P12 §C3) — they set this to 0, and
# tests/test_p12_test_infrastructure.py pins the production default at 1.5 so the
# policy itself stays asserted.
RAG_SIDECAR_RETRY_BACKOFF_S: float = _safe_float(
    os.getenv("RAG_SIDECAR_RETRY_BACKOFF_S"), 1.5)
# While the gpu-switch helper reports the 4070 in "image" mode the RAG
# sidecars are provably down — skip the dense leg BEFORE the first failed
# attempt and answer from lexical-only retrieval (with the leg recorded in
# turn logs). Set 0 if your EMBED_URL is NOT on the switched card (e.g. the
# embedder lives on the chat GPU) and dense stays live during image windows.
RAG_IMAGE_MODE_LEXICAL_ONLY: bool = _safe_bool(
    os.getenv("RAG_IMAGE_MODE_LEXICAL_ONLY"), True)

# ── Selection-time near-duplicate dedup (Tier 1 item 4, #39 plan / FM2) ────
# A ranked chunk whose embedding sits within cosine RAG_DEDUP_COSINE_TAU of an
# ALREADY-ATTACHED chunk is skipped — one representative per sibling cluster,
# so near-identical entries (Cloak/Boots of Elvenkind ×N, Saddlebag items)
# can't saturate the attach budget. The representative's file entry gets a
# "(near-duplicates omitted: …)" note so the model knows the list is trimmed.
# Chunks without an embedding (lexical-only hits) are never deduped. Set
# RAG_DEDUP_ENABLED=0 to disable.
RAG_DEDUP_ENABLED: bool = _safe_bool(os.getenv("RAG_DEDUP_ENABLED"), True)
RAG_DEDUP_COSINE_TAU: float = _safe_float(os.getenv("RAG_DEDUP_COSINE_TAU"), 0.92)

# ── Agent mode: bounded tool-calling loop (#39, research doc §3) ──────────
# When triggered, the model gets five in-process tools (search_kb /
# read_section / list_sections / find_in_kb / list_sessions — kb/tools.py),
# batchable per turn (independent calls run in parallel), for up to
# RAG_AGENT_MAX_ITERATIONS decision turns / RAG_AGENT_MAX_TOOL_CALLS total
# calls within RAG_AGENT_BUDGET_SECONDS of wall clock; any cap, parse error,
# or timeout falls back to a single-turn answer with the best context gathered.
# RAG_AGENT_MODE: off (default — fast path only) | auto (trigger on low top
# rerank score or enumeration-shaped queries) | always (every /ai turn).
RAG_AGENT_MODE: str = os.getenv("RAG_AGENT_MODE", "off").strip().lower()
# CRAG gate: agent mode triggers in "auto" when the top Qwen rerank score is
# BELOW this — i.e. retrieval itself is unsure (benchmark: hits ≥ 0.65,
# negatives ≤ 0.36). No rerank score available → no trigger (fast path).
RAG_AGENT_SCORE_GATE: float = _safe_float(os.getenv("RAG_AGENT_SCORE_GATE"), 0.55)
RAG_AGENT_BUDGET_SECONDS: int = _positive_int("RAG_AGENT_BUDGET_SECONDS", os.getenv("RAG_AGENT_BUDGET_SECONDS"), 45)
RAG_AGENT_MAX_ITERATIONS: int = _safe_int(os.getenv("RAG_AGENT_MAX_ITERATIONS"), 2)
# Raised 4→6 once the tool set gained millisecond-scale CPU tools
# (find_in_kb, list_sessions): with parallel batch execution the binding
# constraint is the wall-clock budget, not call count — 6 covers the
# common enumeration shape (1 find + up to 5 targeted reads).
RAG_AGENT_MAX_TOOL_CALLS: int = _safe_int(os.getenv("RAG_AGENT_MAX_TOOL_CALLS"), 6)
# Hits returned per search_kb tool call (snippet ≈300 chars each).
RAG_AGENT_SEARCH_TOP_K: int = _safe_int(os.getenv("RAG_AGENT_SEARCH_TOP_K"), 8)

# ── Streaming AI responses (P3 #24) ────────────────────────────────────────
# When on, /ai streams the completion token-by-token and progressively edits a
# single Discord message as the text grows (instead of the user staring at a
# typing indicator until the full reply is ready). Set AI_STREAM=0 to restore
# the classic "wait, then deliver the whole reply" behaviour. This is an
# OPT-IN: the reply is built up by editing one message, which suits most
# setups, but a couple of Discord/local-backend edge cases (and the very long
# reply paths that re-deliver as multi-message chunks) are simpler with the
# proven non-streaming path, so it defaults to off.
AI_STREAM: bool = _safe_bool(os.getenv("AI_STREAM"), True)
# Wall-clock budget (seconds) for the LLM rewrite call itself — applies when
# the chat model is already resident on the backend (or its load state is
# unknown). Keep this tight: a slow WARM call is a real stall (e.g. thinking-
# mode leakage) and failing fast beats dragging every answer.
RAG_REWRITE_BUDGET_SECONDS: int = _positive_int("RAG_REWRITE_BUDGET_SECONDS", os.getenv("RAG_REWRITE_BUDGET_SECONDS"), 10)
# Extended rewrite budget used ONLY when the backend reports the chat model as
# not loaded (LM Studio /v1/models ``loaded=false``): the first call pays the
# weight-load cost (~30-50 s on :8888), which the main completion would pay
# anyway — so let the concurrent rewrite call absorb the load and keep the
# expansions instead of failing at the tight warm budget (2026-10-16).
RAG_REWRITE_LOAD_BUDGET_SECONDS: int = _positive_int(
    "RAG_REWRITE_LOAD_BUDGET_SECONDS", os.getenv("RAG_REWRITE_LOAD_BUDGET_SECONDS"), 90)

# ════════════════════════════════════
#  INPUT VALIDATION
# ════════════════════════════════════
# Hard cap on user prompt length (chars).  Prevents a user from pasting
# 100 K+ chars which would blow past any context window once RAG is added.
MAX_INPUT_CHARS: int = _loud_zero(
    "MAX_INPUT_CHARS",
    _safe_int(os.getenv("MAX_INPUT_CHARS"), 50_000),
    "EVERY message is refused as too long (bot_core/ai_client.py compares the "
    "message against this cap).",
)

# ════════════════════════════════════
#  RATE LIMITING
# ════════════════════════════════════
# Max AI requests per user in a sliding window.
# Both accept 0, and neither means "off" in the limiter: MAX=0 refuses EVERY AI
# request on the first turn of the window (``len(hits) >= 0`` is always true),
# WINDOW=0 prunes every previous hit, so the limiter lets everything through.
# A negative MAX is worse than 0 in effect but reads as a typo. The values are
# kept (an operator who set 0 meant something) — the silence is what _loud_zero
# removes (P4, same pattern as the RAG counts).
AI_RATE_LIMIT_MAX: int = _loud_zero(
    "AI_RATE_LIMIT_MAX",
    _safe_int(os.getenv("AI_RATE_LIMIT_MAX"), 5),
    "EVERY AI request is refused as rate-limited (bot_core/ai_client.py::_SlidingWindowRateLimiter.check).",
)
AI_RATE_LIMIT_WINDOW: int = _loud_zero(
    "AI_RATE_LIMIT_WINDOW",
    _safe_int(os.getenv("AI_RATE_LIMIT_WINDOW"), 60),
    "the per-user AI rate limit lets every request through (no hit survives the window).",
)



# ════════════════════════════════════════════════════════════════
#  PROCESS LIFECYCLE (P10)
# ════════════════════════════════════════════════════════════════
# How long on_shutdown waits for background tasks it has cancelled before it
# closes the sidecars anyway (main.py::on_shutdown, P10 §E). Cancelling a task is
# a REQUEST: the task only stops at its next await, and a task that swallows
# CancelledError never stops at all. Without a bound the shutdown was not
# observable — measured on the shipped tree, right after `await on_shutdown()`
# the task was still done()=False cancelled=False and still in the registry, which
# is after discord.py has already closed the event loop under it.
# This is NOT an AI clock (AI_TIMEOUT_S / *_AGENT_BUDGET_S / AI_CALL_DEADLINE_S
# are about generation); it is the window in which the process says goodbye.
BOT_SHUTDOWN_DRAIN_S: float = _positive_float(
    "BOT_SHUTDOWN_DRAIN_S", os.getenv("BOT_SHUTDOWN_DRAIN_S"), 5.0
)
