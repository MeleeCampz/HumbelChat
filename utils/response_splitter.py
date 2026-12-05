"""Paragraph-aware response splitting for long Discord messages.

Discord hard-limits messages at 2000 characters. This module keeps every
emitted chunk below a configurable safe budget so there is still room for the
`[N/M]` metadata prefix added by :func:`send_long_response`, and it accounts
for the optional character header so header + body never exceeds that budget
(code review §3.8).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import discord

log = logging.getLogger("bot.splitter")

DISCORD_MSG_LIMIT: int = 2000
# Leave room for the `[N/M] ` metadata prefix.  Ten characters covers a
# realistic chunk count while still staying under Discord's 2000-char limit.
DISCORD_SAFE_CHUNK: int = 1990

# What the rest of the bot may call.  Commands used to reach into this module's
# private `_split_long_message` from three places, which made a shared helper
# look like an implementation detail while four modules depended on it.
__all__ = [
    "DISCORD_MSG_LIMIT",
    "DISCORD_SAFE_CHUNK",
    "split_long_message",
    "send_long_response",
    "send_long_response_embedded",
]


def _split_long_paragraph(text: str, limit: int) -> list[str]:
    """Split a single paragraph so each piece is at most *limit* chars."""
    pieces: list[str] = []
    current = ""

    for line in text.splitlines(keepends=True):
        if len(line) > limit:
            if current:
                pieces.append(current)
                current = ""
            for i in range(0, len(line), limit):
                pieces.append(line[i : i + limit])
            continue

        if not current:
            current = line
            continue

        candidate = current + line
        if len(candidate) <= limit:
            current = candidate
        else:
            pieces.append(current)
            current = line

    if current:
        pieces.append(current)

    return pieces


def split_long_message(
    text: str, header_text: str = "", limit: int | None = None,
) -> list[str]:
    """Split *text* into chunks that respect Discord's message limit.

    When the text has to be split, ``header_text`` is included in every chunk
    and counts against the chunk budget. A reply that fits in ONE chunk is
    returned bare — the room for the header is reserved, not charged, so the
    single chunk of a just-fits reply carries no header. Callers that must show
    their header either way prepend it themselves (``/ocr`` does); the budget is
    already held back, so that stays inside the limit.

    The function prefers paragraph boundaries, then line boundaries, then hard
    line cuts for extremely long tokens or URLs.

    Args:
        text: The full reply text.
        header_text: Optional prefix (e.g. ``"--- Character ---"``) prepended to
            every chunk **when the text has to be split** (see above).
        limit: Chunk budget, when the caller has its OWN wrapper to add on top
            of the header.  ``/image``'s dry run wraps each piece in a code
            fence and ``/ocr`` prefixes a part counter: budgeting the chunk at
            the module default and then adding a header afterwards is what let
            a 1989-char chunk leave as a 2007-char message (2026-11-30 audit).
            Capped at Discord's hard 2000 either way.

    Returns:
        A list of chunks ready to send as separate Discord messages.
    """
    if not text:
        return [""]

    header_prefix = f"{header_text}\n" if header_text else ""
    max_chunk = min(limit or DISCORD_SAFE_CHUNK, DISCORD_MSG_LIMIT)
    body_limit = max(1, max_chunk - len(header_prefix))

    if len(header_prefix + text) <= max_chunk:
        return [text]

    chunks: list[str] = []
    current_chunk_body = ""

    for paragraph in text.split("\n\n"):
        separator = "\n\n" if current_chunk_body else ""

        if len(current_chunk_body + separator + paragraph) <= body_limit:
            current_chunk_body += separator + paragraph
            continue

        if current_chunk_body:
            chunks.append(current_chunk_body)
            current_chunk_body = ""

        if len(paragraph) <= body_limit:
            current_chunk_body = paragraph
            continue

        paragraph_pieces = _split_long_paragraph(paragraph, body_limit)
        current_chunk_body = paragraph_pieces[0]
        for piece in paragraph_pieces[1:]:
            chunks.append(current_chunk_body)
            current_chunk_body = piece

    if current_chunk_body:
        chunks.append(current_chunk_body)

    return [f"{header_prefix}{chunk}".strip() for chunk in chunks if chunk.strip()]


async def send_long_response(
    source: discord.Interaction | discord.Message,
    reply_text: str,
    char_name: str = "",
) -> None:
    """Send *reply_text* to a Discord channel following up on *source*.

    Works with both Slash Commands (``followup.send``) and prefix commands
    (``reply``). Chunks long responses into paragraph-aware pieces.

    Args:
        source: The Discord interaction/message to follow up from.
        reply_text: The full reply content.
        char_name: Display name for header metadata.
    """
    # Discord has no HTML support.  The model occasionally emits <table>
    # markup — convert it to a readable pipe table and strip any other stray
    # tags BEFORE chunking, so raw markup can never ship on this path either.
    from utils.embed_formatter import sanitize_html
    reply_text = sanitize_html(reply_text)

    chunks = split_long_message(reply_text, f"--- {char_name} ---" if char_name else "")
    # A single-message reply carries NO part counter — the rule the module already
    # documents ("a just-fits reply carries no header") and that /ocr pins
    # (test_utility_commands: "a reply that fits ONE message carries its header and no
    # part counter"). This is the fallback `send_long_response_embedded` takes for a
    # reply too small to embed, so before this EVERY short plain `!ai`/`/ai` answer
    # shipped as "[1/1] …", which reads like the first page of something longer.
    multi = len(chunks) > 1

    for idx, chunk in enumerate(chunks, 1):
        meta = f"[{idx}/{len(chunks)}] " if multi else ""
        full_msg = f"{meta}{chunk}".strip()

        try:
            if hasattr(source, "followup"):
                msg = await source.followup.send(full_msg)
            else:
                msg = await source.reply(full_msg)
        except Exception as e:
            # One failed chunk used to abort the whole loop with the exception
            # still in flight: every remaining part was never attempted and the
            # user was left holding half an answer with no sign anything was
            # missing (the same defect audit L7 fixed for /session_info, in the
            # path EVERY AI reply goes through).  Say what is missing, then stop.
            log.error("DELIVER chunk %d/%d failed: %s — %d part(s) not sent",
                      idx, len(chunks), e, len(chunks) - idx + 1)
            try:
                missing = len(chunks) - idx + 1
                tail = f"⚠️ Delivery interrupted — {missing} of {len(chunks)} part(s) could not be sent."
                if hasattr(source, "followup"):
                    await source.followup.send(tail)
                else:
                    await source.reply(tail)
            except Exception as e2:
                log.warning("could not even report the interrupted delivery: %s", e2)
            return
        log.info(
            "DELIVER chunk %d/%d: msg_id=%s len=%d first=%r",
            idx, len(chunks), getattr(msg, "id", None),
            len(full_msg), full_msg[:60],
        )


async def send_long_response_embedded(
    source: discord.Interaction | discord.Message,
    reply_text: str,
    char_name: str = "",
) -> bool:
    """Deliver *reply_text* as structured Discord embed(s).

    The reply is parsed into one or more ``discord.Embed`` objects (title +
    description + inline fields; tables become aligned monospace blocks —
    see :mod:`utils.embed_formatter`).  Works with both Slash Commands
    (``followup.send``) and prefix commands (``reply``), mirroring
    :func:`send_long_response`.

    Returns ``True`` when the reply was fully delivered as embeds.  Returns
    ``False`` — without sending anything — when the reply is too small to
    benefit from embed formatting or an API error occurs, so callers can fall
    back to plain-text delivery.  The function never raises.
    """
    try:
        from utils.embed_formatter import build_embeds_for_channel

        embeds = build_embeds_for_channel(reply_text, title_override=char_name)
        if not embeds:
            log.debug("DELIVER embedded: no embed produced — plain-text fallback")
            return False

        # Discord allows at most 10 embeds per message.  Batch the embeds so
        # a long reply becomes ONE compact message (embed style) instead of
        # a flood of single-embed messages; only pathologically long replies
        # (>10 sections) spill into a second message.
        _MAX_EMBEDS_PER_MSG = 10
        for i in range(0, len(embeds), _MAX_EMBEDS_PER_MSG):
            batch = embeds[i : i + _MAX_EMBEDS_PER_MSG]
            kw: dict[str, Any] = {"embeds": batch} if len(batch) > 1 else {"embed": batch[0]}

            if hasattr(source, "followup"):
                # discord.py's Webhook.send stubs don't model content=None +
                # dynamic embed/embeds kwargs (runtime accepts both).
                msg = await source.followup.send(content=None, **kw)  # type: ignore[call-overload]
            else:
                msg = await source.reply(content=None, **kw)
            log.info(
                "DELIVER embeds %d-%d/%d: msg_id=%s total_fields=%d",
                i + 1, i + len(batch), len(embeds), getattr(msg, "id", None),
                sum(len(e.fields) for e in batch),
            )
        return True
    except Exception as e:
        # A formatting/API hiccup must never leave the user with NO answer —
        # signal the caller to fall back to plain text.
        log.warning("DELIVER embedded failed (%s) — falling back to plain text", e)
        return False
