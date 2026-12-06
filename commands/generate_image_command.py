"""/generate_image (#42) — generate an image via the Studio diffusion model.

Flow (see bot_core/images.py for the why; GPU-split 2026-11):
1. defer with a placeholder ("Generating…")
2. prompt rewrite on the CHAT backend (INFER_URL / Strata on its own card)
   while the 4070 is in rag mode — the rewrite's KB tools need the reranker,
   so it ALWAYS runs before the mode switch — unless ``--raw``
3. bot_core.images.generate_image switches the 4070 into image mode, paints,
   and switches back to rag mode in a finally. NO AI-slot hold: chat runs on
   a different backend/card and is unaffected by painting.
4. deliver the final text + PNG IN PLACE on the progress message (edit() can
   add attachments — Discord API + discord.py 2.7); only if that edit fails
   does it degrade to a fresh follow-up message
"""
from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, cast
import io
import logging
import time

import discord

from bot_core import channel_delivery as cd
from bot_core import image_format
from bot_core import progress
from bot_core import image_records
from bot_core.images import (
    ImageGenError,
    OpenAIError,
    generate_image,
    generate_images,
    image_gen_configured,
    prepare_frames,
    resolve_size,
)
from config.settings import IMAGE_DEFAULT_SIZE

log = logging.getLogger("bot.commands.generate_image")

_PROMPT_PREVIEW_CHARS = 80

#: The dry-run answer is the FINAL prompt, and the composer's budget is
#: IMAGE_PROMPT_BASE_CHARS + IMAGE_PROMPT_CHARS_PER_FIGURE per figure, capped at
#: IMAGE_PROMPT_MAX_CHARS (3600).  Measured composed prompts in logs/bot.log run
#: 1921 / 2440 / 2729 / 3121 / 3585 / 3595 / 3599 chars, so the dry-run reply was
#: over Discord's 2000-char cap for any scene of 3+ figures: a 400 on an
#: un-wrapped followup.send, and the user saw only "command failed" (audit
#: 2026-11-30).  Both header forms are reserved below, so no piece can leave the
#: function too long.
_DRY_HEAD_SINGLE = "🔍 **Dry run — nothing generated.** Final prompt that would be sent:"
_DRY_HEAD_PART_MAX = "🔍 **Dry run — final prompt** (part 999/999):"
_FENCE_OPEN = "```\n"
_FENCE_CLOSE = "\n```"


async def _send_dry_run_prompt(interaction: discord.Interaction, final_prompt: str) -> None:
    """Post the dry-run prompt in pieces that each fit one Discord message.

    Every part is a self-contained code block (the fence is opened and closed
    per message, so a copy-paste of one part is still a valid prompt fragment),
    and the chunk budget is reserved against the LONGEST header either form can
    produce plus the two fence lines.
    """
    from utils.response_splitter import split_long_message

    worst_head = max(len(_DRY_HEAD_SINGLE), len(_DRY_HEAD_PART_MAX))
    budget = max(1, cd.MAX_MESSAGE_CHARS - worst_head - 1 - len(_FENCE_OPEN) - len(_FENCE_CLOSE))
    pieces = split_long_message(final_prompt, "", limit=budget)
    total = len(pieces)
    for i, piece in enumerate(pieces, start=1):
        head = (_DRY_HEAD_SINGLE if total == 1
                else f"🔍 **Dry run — final prompt** (part {i}/{total}):")
        # Every part goes through the reply surface: escaped, mention-safe, and —
        # if this command's own window has already closed — posted in the channel
        # instead of dying as a 50027.
        await cd.reply_to_interaction(
            interaction, f"{head}\n{_FENCE_OPEN}{piece}{_FENCE_CLOSE}", label="/image",
        )


def attachments(painted: list[bytes], stamp: int
                ) -> tuple[list[discord.File], list[dict[str, object]]]:
    """What the channel receives, one Discord file per painted frame (#88).

    Each frame is encoded ONCE, at the delivery boundary: `bot_core/image_format` decides webp vs
    the PNG as painted (a codec must never cost the user their image), and the returned metadata
    is what the record's `deliver` stage carries — the renderer's byte count is already on the
    paint line, so the two sizes never get confused.
    """
    files: list[discord.File] = []
    delivered: list[dict[str, object]] = []
    for i, blob in enumerate(painted, 1):
        data, filename = image_format.attachment(blob, f"image-{stamp}-{i}")
        delivered.append({"format": filename.rsplit(".", 1)[-1], "bytes": len(data)})
        files.append(discord.File(io.BytesIO(data), filename=filename))
    return files, delivered


async def handle_generate_image_command(
    interaction: discord.Interaction,
    prompt: str,
    raw: bool = False,
    size: str | None = None,
    dry_run: bool = False,
) -> None:
    """Generate an image from ``prompt`` and send it as a PNG message.

    ``dry_run`` (#65b): do the prompt work (rewrite unless ``raw``) and reply
    with the FINAL prompt that would be sent to the image backend — no model
    swap, no generation. For iterating on prompts without burning generations.

    Progress updates: a short follow-up message is edited at each phase
    (prompt → loading → painting) so the long GPU-idle swap windows read as
    visible progress instead of a frozen "bot is thinking". (discord.py's
    response.defer() takes no content kwarg — hence the separate message.)
    """
    await interaction.response.defer()

    if not image_gen_configured():
        await cd.reply_to_interaction(
            interaction,
            "⚠️ Image generation is not configured. Set `IMAGE_MODEL` in `.env` "
            "(e.g. `unsloth/Qwen-Image-2.1-Turbo-GGUF`) and restart the bot.",
            label="/image",
        )
        return

    prompt = (prompt or "").strip()
    if not prompt:
        await cd.reply_to_interaction(
            interaction, "⚠️ Nothing to paint — give me a prompt.", label="/image",
        )
        return

    try:
        side = resolve_size(size)
    except ImageGenError as e:
        # §D: resolve_size raises our own sentence about the size the user asked
        # for — safe to show, but it goes through the surface so it is escaped and
        # measured like everything else this command echoes.
        await cd.reply_to_interaction(
            interaction, f"⚠️ {cd.error_phrase(e, own=True)}", label="/image",
        )
        return

    # Progress message (after the early-return checks above): edited per phase
    # AND it is the final answer — edit() can add attachments (Discord API +
    # discord.py 2.7), so the finished text+image replace the last update
    # in place: ONE message, live feedback preserved.
    # discord.py types followup.send through its @modify() flow-control decorator,
    # whose Awaitable protocol makes mypy infer None for the awaited result (P9 §G).
    # Every progress update below is a .edit()/.delete() on it, so the value is pinned
    # to the type it actually is at runtime instead of leaving a None-shaped hole.
    progress_msg = cast(discord.WebhookMessage, await interaction.followup.send("🎨 Preparing prompt…"))

    # One progress surface, shared with the session batch (bot_core.progress): every
    # edit is best-effort, retirement is explicit, and the phase→sentence mapping is
    # this command's own (a session batch paints "2/3", /image paints a pixel size).
    reporter = progress.ProgressReporter(progress_msg, label="/image")

    async def _progress(text: str) -> None:
        await reporter.say(text)

    async def _cleanup() -> None:
        await reporter.retire()

    async def _fail(text: str) -> None:
        """Answer a failed /image, whatever state the interaction window is in.

        §E, measured against the shape this command already knows about: the
        SUCCESS path degrades to an ordinary channel message when the 15-minute
        webhook token is gone (a rewrite waiting on the previous paint window plus
        the queue behind `_gen_lock` can spend it). The two FAILURE replies here
        went straight onto `followup.send`. On that same expired window the send
        raised `NotFound`, which escaped the handler — and `await _cleanup()` on
        the line after it never ran. The command ended having deleted its own
        "🖌️ Painting…" message and posted nothing: silence, about a failure that
        was in the log and nowhere the user could see it.

        So: deliver first, retire the placeholder only once something actually
        landed. If nothing can land, the placeholder stays as the trace.
        """
        if await cd.reply_to_interaction(interaction, text, label="/image"):
            await _cleanup()
            return
        # Last resort: an EDIT of a message that already exists is not bound by
        # the interaction window either.
        try:
            await progress_msg.edit(content=text)
            log.info("/image: the failure notice was written onto the progress message instead")
        except Exception as exc:  # noqa: BLE001 — nothing left to try
            log.error("/image: could not deliver the failure notice to channel %s (%s) — "
                      "leaving the progress message as the only trace",
                      getattr(interaction, "channel_id", None), exc)

    # 1) Rewrite FIRST, on the chat backend while rag mode is live (its KB
    #    tools include the reranker — a mode switch would take it offline).
    #    The channel is the memory key: "again, but with torches" is an edit of
    #    the frame this channel just painted, not a fresh request.
    def _prep_phase(name: str) -> Coroutine[Any, Any, None] | None:
        # A rewrite that needs a vault lookup while the card is PAINTING the
        # previous image waits for that window (the search sidecars are stopped
        # during it and come back with it). Say so: a silent pause reads as a
        # stalled bot.
        if name == "awaiting_lookup":
            return _progress("📖 Waiting for the image now painting to finish — "
                             "this prompt needs a vault lookup, and the search "
                             "sidecars are down while the card paints…")
        return None

    # One record for this request (pipeline v2): the rewrite line is written by
    # prepare_prompt, the paint line by the backend — same id, so a later look at
    # dev.log's findings does not have to reconstruct the plan.
    channel = ((interaction.guild_id, interaction.channel_id)
               if interaction.guild_id is not None and interaction.channel_id is not None
               else None)
    record = image_records.begin(
        request=prompt, source="slash", channel=channel, model="")
    frames = await prepare_frames(
        prompt, raw=raw,
        memory_key=(interaction.guild_id, interaction.channel_id),
        on_phase=_prep_phase, record=record)
    final_prompt = frames[0]

    # Dry run (#65b): show exactly what would be sent — no mode switch, no image.
    if dry_run:
        log.info("dry-run: returning %d final prompt(s) without generating (%d chars)",
                 len(frames), sum(len(f) for f in frames))
        await _send_dry_run_prompt(interaction, "\n\n".join(frames))
        await _cleanup()
        return

    # 2) The image-mode window: switch to image mode (only when needed),
    #    paint, switch back to rag afterwards (inside generate_image).
    await _progress("📖 Prompt ready — switching the GPU to image mode…")

    def _phase_text(name: str) -> str:
        if name == "loading":
            return "📖 Prompt ready — loading the image model (up to a minute)…"
        if name.startswith("painting"):
            # `side` is None when the user gave no size — the effective default is
            # applied inside the backend; show that, not "None". A batch adds its
            # fraction ("painting 2/2"), which is worth keeping in the line.
            frac = name.split(maxsplit=1)[1] if " " in name else ""
            suffix = f" {frac}" if frac and frac != "1/1" else ""
            return f"🖌️ Painting… ({side or IMAGE_DEFAULT_SIZE} px){suffix}"
        return ""

    _phase = reporter.phase_hook(_phase_text)

    try:
        if len(frames) == 1:
            png = await generate_image(final_prompt, size=side, on_phase=_phase,
                                       record=record)
            painted = [png]
        else:
            # A big cast is painted as frames in ONE image-mode window: the split is
            # the composer's decision (`frames_for`), and switching the card once per
            # frame would cost a restore and a reload between panels.
            await _progress(f"🖌️ Painting {len(frames)} frames in one window…")
            results = await generate_images(frames, size=side, on_phase=_phase,
                                            records=[record] * len(frames))
            errors = [r for r in results if isinstance(r, BaseException)]
            painted = [r for r in results if not isinstance(r, BaseException)]
            if not painted:
                raise ImageGenError(str(errors[0]) if errors else "no frames painted")
            png = painted[0]
    except ImageGenError as e:
        log.error("image generation failed: %s", e, exc_info=True)
        await _fail(f"⚠️ Image generation failed: {cd.error_phrase(e, own=True)} "
                    "Try again in a moment.")
        return
    except (OpenAIError, asyncio.TimeoutError) as e:
        # Backend connectivity / non-transient API errors / per-image timeout —
        # user-safe reply instead of an unhandled slash-command exception. §D:
        # the library's own words (which quote the request they failed on) stay
        # in the log; the channel gets the class name.
        log.error("image generation backend error: %s", e, exc_info=True)
        await _fail("⚠️ Image generation failed "
                    f"({cd.error_phrase(e)}). Try again in a moment.")
        return

    preview = prompt[:_PROMPT_PREVIEW_CHARS]
    if len(prompt) > _PROMPT_PREVIEW_CHARS:
        preview += "…"
    if len(painted) > 1:
        preview += f" ({len(painted)} frames)"
    stamp = int(time.time())
    # #88: what leaves the bot is webp (12-14% of the PNG, measured — `image_format`), for every
    # frame of a split cast. Each frame is encoded ONCE; a failed conversion ships the PNG it
    # painted, with one log line, because a codec must never cost the user their image.
    files = []
    delivered: list[dict[str, object]] = []
    for i, blob in enumerate(painted, 1):
        data, filename = image_format.attachment(blob, f"image-{stamp}-{i}")
        delivered.append({"format": filename.rsplit(".", 1)[-1], "bytes": len(data)})
        files.append(discord.File(io.BytesIO(data), filename=filename))
    # Both numbers on one record: `paint.bytes` is what the renderer produced, `delivered` is what
    # the channel got (#88). They are different questions and a reader must never have to guess
    # which one a size refers to.
    if delivered:
        # Its own stage: the paint line already carries the renderer's numbers, so this one
        # answers "what did the channel get" without overwriting them.
        record.stage = "deliver"
        record.paint = {"delivered": delivered}
        image_records.write(record)
    # Final answer IN PLACE on the progress message (text + images together).
    try:
        await progress_msg.edit(content=f"🎨 {preview}", attachments=files)
    except Exception as exc:  # noqa: BLE001 — degrade to a fresh message
        # The usual reason this edit dies is the interaction's webhook token
        # (15 min from the INTERACTION): a rewrite that waited on the previous
        # paint window plus the queue behind _gen_lock can spend it.  A fresh
        # follow-up is bound by the same token, so the painted PNG used to be
        # lost with a text-only "command failed" — post it as an ordinary
        # channel message instead, which has no such window.
        log.warning("final in-place edit failed (%s) — posting the finished image as a channel message", exc)
        from bot_core.channel_delivery import post_outside_interaction
        if await post_outside_interaction(interaction, f"🎨 {preview}",
                                          label="/image", files=files):
            # The progress placeholder now says "Painting…" above the answer that
            # already landed underneath it — retire it.
            await _cleanup()
        else:
            log.error("/image: the finished image could not be posted to channel %s — "
                      "it is lost for this request (the prompt is in the log)",
                      getattr(interaction, "channel_id", None))
