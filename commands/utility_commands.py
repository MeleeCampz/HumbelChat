"""Utility slash commands: remind, ocr, summarize, translate."""
from __future__ import annotations

import asyncio
import base64
import logging

import discord

from config.settings import (
    DEFAULT_MODEL,
    FALLBACK_MODELS,
    SUMMARY_CALL_MAX_TOKENS,
    SUMMARY_REASONING_EFFORT,
)
from bot_core.history import get_active_char_key, get_history
from bot_core import channel_delivery as cd
from bot_core.ai_client import (
    _create_with_reasoning_fallback,
    _make_client,
    _validate_model,
    complete_text,
)
from bot_core.errors import extract_reply_text
from config.characters import get_character

log = logging.getLogger("bot.utility_commands")

# OCR download guards (code review §1.9)
OCR_DOWNLOAD_TIMEOUT = 30.0   # seconds
OCR_MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
# NOTE: .heic/.heif are intentionally NOT listed — Discord attachments arrive
# without a usable MIME mapping for them and the vision backend rejects them.
OCR_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".tif")

# /summarize <url> fetch guard (P1 #16): stream + cap so an oversized response
# is aborted mid-download instead of being buffered whole. The summariser only
# ever slices the first 32 KB of the body, so we never need more than this.
SUMMARIZE_MAX_FETCH_BYTES = 1 * 1024 * 1024  # 1 MB

# Extension → MIME type for the data-URI sent to the vision model.
_OCR_MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
}
OCR_TEXT_EXTS = (".txt", ".md", ".csv", ".json", ".log", ".xml", ".html", ".htm", ".ini", ".yaml", ".yml")


def _resolve_utility_model(
    guild_id: int | None,
    channel_id: int | None,
) -> tuple[str, float | None, int | None]:
    """Resolve (model, temperature, max_tokens) from the channel's active
    character, falling back to DEFAULT_MODEL when unset (code review §1.8).
    """
    char_key = get_active_char_key(guild_id, channel_id)
    char = get_character(char_key)
    model = (char.model if (char and char.model) else "").strip()
    if not model:
        return (DEFAULT_MODEL or ""), None, None
    temp = getattr(char, "temperature", None)
    max_tok = getattr(char, "max_tokens", None)
    return model, temp, max_tok


async def _validated_utility_model(guild_id: int | None, channel_id: int | None) -> str:
    """Resolve + guard against stale model slugs (P0 model-not-found guard)."""
    model, _, _ = _resolve_utility_model(guild_id, channel_id)
    client = _make_client()
    return await _validate_model(client, model)


# ── Remind ───────────────────────────────────────────────────────────────

async def handle_remind_command(
    interaction: discord.Interaction,
    time_value: int,
    time_unit: str,
    message: str,
) -> None:
    """Schedule a one-time reminder."""
    multipliers = {
        "second": 1, "seconds": 1, "s": 1,
        "minute": 60, "minutes": 60, "min": 60, "m": 60,
        "hour": 3600, "hours": 3600, "hr": 3600, "h": 3600,
    }
    unit_lower = time_unit.lower()
    if unit_lower not in multipliers:
        await interaction.response.send_message(
            f"Unknown unit ``{time_unit}``. Use: seconds, minutes, hours."
        )
        return

    delay = time_value * multipliers[unit_lower]
    if delay < 10:
        await interaction.response.send_message(
            "Reminder must be at least 10 seconds in the future."
        )
        return

    # P1 #15: cap absurd delays (e.g. 10^9 s) so the reminder — and its
    # background task — doesn't live forever. Tell the user we clamped it.
    from bot_core.reminders import MAX_REMINDER_DELAY_SEC, clamp_reminder_delay
    clamped = delay > MAX_REMINDER_DELAY_SEC
    delay = clamp_reminder_delay(delay)

    if interaction.channel is None:  # pragma: no cover - slash commands carry a channel
        # Explicit guard, not `assert`: stripped under `python -O`, it would turn
        # this into an AttributeError on None.
        raise RuntimeError("/remind: interaction has no channel")
    channel_id = interaction.channel.id

    # Fail fast: refuse to schedule into a channel we cannot actually write
    # to (e.g. private channels with View Channel denied on @everyone) —
    # such a reminder could never be delivered.
    from bot_core.channel_delivery import can_post_in_channel
    if not await can_post_in_channel(interaction):
        await interaction.response.send_message(
            "⚠️ I can't send messages in this channel — I'm missing **View Channel** "
            "and/or **Send Messages** permission (check the @everyone / role "
            "overwrites). Set the reminder in a channel I can post to, or give "
            "me access first.",
        )
        return

    await interaction.response.defer()

    # Persist + schedule via the reminder store (survives restarts)
    from bot_core.reminders import schedule_reminder
    schedule_reminder(channel_id, message, delay)

    # Explicit singular map — the old rstrip("s") produced "3 second" (wrong),
    # kept "1 seconds" (wrong) and turned a bare "s" into "" (audit L4).
    # time_unit is already validated against {seconds, minutes, hours} above.
    _UNIT_SINGULAR = {"seconds": "second", "minutes": "minute", "hours": "hour"}
    unit_word = (
        _UNIT_SINGULAR.get(time_unit.lower(), time_unit)
        if time_value == 1 else time_unit
    )
    if clamped:
        prompt_text = (
            f"✅ Reminder set for **{delay // 86400} days** from now "
            f"(max I can schedule — you asked for more)."
        )
    else:
        prompt_text = "✅ Reminder set for **" + str(time_value) + " " + unit_word + "** from now!"
    confirmation = prompt_text + f'\n📝 I\'ll ping you with: "{message}"'
    await interaction.followup.send(confirmation)


# ── OCR ──────────────────────────────────────────────────────────────────

async def handle_ocr_command(
    interaction: discord.Interaction,
    image: discord.Attachment | None = None,
) -> None:
    """Vision-based OCR."""
    await interaction.response.defer()

    if not image:
        await interaction.followup.send("⚠️ Please attach an image.")
        return

    # Non-image guards (code review §1.9): refuse text/unknown extensions
    # *before* spending a download on a file the vision model can't read.
    fn = (image.filename or "").lower()
    if fn.endswith(OCR_TEXT_EXTS):
        await interaction.followup.send(
            f"⚠️ `{image.filename}` looks like a text file — no OCR needed. "
            "Attach an actual image (PNG/JPG/GIF/WebP).",
        )
        return
    if fn and not fn.endswith(OCR_IMAGE_EXTS):
        await interaction.followup.send(
            f"⚠️ `{image.filename}` doesn't look like an image. "
            f"Supported: {', '.join(sorted(set(OCR_IMAGE_EXTS)))}.",
        )
        return

    # Download guards (code review §1.9): timeout + max size on the bytes.
    # Read via the Discord attachment API (discord.py's own session applies
    # its own timeout; we bound this read step explicitly).
    try:
        img_data = await asyncio.wait_for(image.read(), timeout=OCR_DOWNLOAD_TIMEOUT)
    except asyncio.TimeoutError:
        await interaction.followup.send("⚠️ Timed out downloading the image.")
        return
    if not img_data:
        await interaction.followup.send("⚠️ Could not download the image.")
        return
    if len(img_data) > OCR_MAX_DOWNLOAD_BYTES:
        await interaction.followup.send(
            f"⚠️ Image too large to process (> {OCR_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB).",
        )
        return

    # MIME detection — map the real extension instead of defaulting to PNG.
    mime = next((m for ext, m in _OCR_MIME_MAP.items() if fn.endswith(ext)), "image/png")

    b64 = base64.b64encode(img_data).decode("utf-8")
    data_uri = f"data:{mime};base64,{b64}"

    model = await _validated_utility_model(
        interaction.guild_id, interaction.channel_id
    )
    client = _make_client()
    try:
        # #20: OCR is mechanical — reasoning off by default (it previously ran
        # uncontrolled at the model default effort); SUMMARY_REASONING_EFFORT
        # overrides. 4xx fallback for backends without the param lives in the
        # helper.
        resp = await _create_with_reasoning_fallback(
            client,
            SUMMARY_REASONING_EFFORT or "off",
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract all text from this image accurately."},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            temperature=0,
            max_tokens=4096,
        )
        # P1 #8: empty `choices` raises AIBackendError → caught below as a
        # friendly "OCR failed" message instead of an IndexError.
        reply = extract_reply_text(resp, default="(no text found)")
    except Exception as e:
        log.error("OCR request failed: %s", e, exc_info=True)
        await interaction.followup.send(
            f"⚠️ OCR failed: {e.__class__.__name__}. The AI backend may be down or the model may not support images.",
            
        )
        return

    # P9 §A/§G: this used to own a local MAX_LEN = 1900 and a local splitter call.
    # The delivery surface owns the 2000-character budget now, with the header and
    # the `[i/n]` counter counted INSIDE it — the header is repeated on every part,
    # including the part that needed no splitting (the 1901–1971 band used to lose
    # it, and the 2026-11-30 audit used to lose the first page of a long OCR the
    # other way: a 1989-char chunk shipped as a 2007-char message).
    await cd.reply_to_interaction(
        interaction, reply, header="🔍 Extracted text:", label="/ocr",
    )


# ── Summarize ────────────────────────────────────────────────────────────

async def handle_summarize_command(
    interaction: discord.Interaction,
    file_url: str | None = None,
) -> None:
    """Summarize recent chat history or a file from a URL."""
    await interaction.response.defer()

    text = ""
    src = ""
    if file_url:
        # P1 #16: hardened fetch — scheme/SSRF guard + streamed size cap (the
        # old code did client.get() + resp.text, buffering the entire body and
        # with no guard against file:// / internal hosts).
        from utils import url_fetch
        try:
            data = await url_fetch.fetch_url(
                file_url, max_bytes=SUMMARIZE_MAX_FETCH_BYTES, timeout=10.0,
            )
            text = data.decode("utf-8", errors="replace")[:32000]
            # §B: the URL is user text and this line is interpolated into the
            # summary reply — it goes through the echo guard like every other
            # piece of text the caller typed.
            src = f"file from `{cd.echo(file_url, 80)}…`"
        except url_fetch.UnsafeUrlError as e:
            # §D: the refusal sentence quotes the URL back; escaped + clamped.
            await cd.reply_to_interaction(
                interaction, f"⚠️ URL not allowed: {cd.error_phrase(e, own=True)}",
                label="/summarize",
            )
            return
        except url_fetch.UrlTooLargeError as e:
            await cd.reply_to_interaction(
                interaction, f"⚠️ {cd.error_phrase(e, own=True)}", label="/summarize",
            )
            return
        except Exception as e:
            log.error("Failed to fetch file_url: %s", e, exc_info=True)
            await cd.reply_to_interaction(
                interaction, f"⚠️ Error fetching URL: {cd.error_phrase(e)}", label="/summarize",
            )
            return
    else:
        guild_id = interaction.guild_id or 0
        ch_history = get_history(guild_id, interaction.channel_id)
        parts = []
        for msg in ch_history[-30:]:
            role_name = {"user": "User", "assistant": "AI"}.get(msg["role"], msg["role"])
            parts.append(f"[{role_name}]: {msg['content']}")
        text = "\n\n".join(parts) if parts else "(no history)"
        src = "recent conversation"

    if not text.strip() or text == "(no history)":
        await interaction.followup.send("⚠️ Nothing to summarize.")
        return

    guild_id = interaction.guild_id or 0
    primary_model, char_temp, _ = _resolve_utility_model(guild_id, interaction.channel_id)
    client = _make_client()

    models_to_try = [primary_model]
    models_to_try.extend(FALLBACK_MODELS)

    summary = None
    for model in models_to_try:
        try:
            # Model-max output (max_tokens omitted unless SUMMARY_CALL_MAX_TOKENS
            # caps it) + reasoning off by default (#20): a short factual summary
            # gains nothing from the reasoning phase, which used to eat the whole
            # 2048-token budget and leave no answer (#9). Override with
            # SUMMARY_REASONING_EFFORT if you want depth here.
            summary = await complete_text(
                client,
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": f"Summarize the following text from {src}. Be concise but complete.",
                    },
                    {"role": "user", "content": text},
                ],
                temperature=0.3,
                max_tokens=max(0, SUMMARY_CALL_MAX_TOKENS) or None,
                reasoning_effort=SUMMARY_REASONING_EFFORT or "off",
            )
            if not summary.strip():
                log.error("Summarize produced an empty answer with model %s", model)
                continue
            break  # Success!
        except Exception as e:
            log.error("Summarize error with model %s: %s", model, e, exc_info=True)
            continue

    if summary is None:
        await interaction.followup.send(
            "⚠️ Failed to generate summary after trying multiple models."
        )
    else:
        # P9 §A: the measured offender. This branch cut the summary at a local
        # MAX_LEN = 1900 and then prefixed a header, so a 59 100-character answer
        # was handed to Discord as a 2023-character FIRST message — 400 Invalid
        # Form Body on part 1, and the remaining 30 parts of a finished summary
        # never sent.
        await cd.reply_to_interaction(
            interaction, summary,
            header=f"📄 **Summary** ({src}):",
            label="/summarize",
        )


# ── Translate ────────────────────────────────────────────────────────────

async def handle_translate_command(
    interaction: discord.Interaction,
    target_language: str,
    source_language: str | None = None,
) -> None:
    """Translate text via the AI provider."""
    await interaction.response.defer()

    parts = target_language.split(":", 1)
    tgt = parts[0].strip()
    text_to = parts[1].strip() if len(parts) > 1 else None

    if not text_to:
        guild_id = interaction.guild_id or 0
        ch_hist = get_history(guild_id, interaction.channel_id)
        last_user = [m["content"] for m in reversed(ch_hist) if m["role"] == "user"]
        text_to = last_user[0] if last_user else None

    if not text_to:
        await interaction.followup.send(
            "⚠️ No text to translate.  Provide text as ``/translate Spanish: Hello world``.",
            
        )
        return

    src_clause = f" from {source_language}" if source_language else ""

    model = await _validated_utility_model(interaction.guild_id, interaction.channel_id)
    client = _make_client()
    try:
        # #20: translation is mechanical — reasoning off by default (it
        # previously ran uncontrolled at the model default effort);
        # SUMMARY_REASONING_EFFORT overrides.
        resp = await _create_with_reasoning_fallback(
            client,
            SUMMARY_REASONING_EFFORT or "off",
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": f"Translate{src_clause} text into {tgt}. Return ONLY translated text.",
                },
                {"role": "user", "content": text_to},
            ],
            temperature=0.3,
            max_tokens=4096,
        )
        # P1 #8: empty `choices` → friendly "Translation failed" (see OCR).
        translated = extract_reply_text(resp, default="(translation failed)")
    except Exception as e:
        log.error("Translate request failed: %s", e, exc_info=True)
        await cd.reply_to_interaction(
            interaction,
            f"⚠️ Translation failed: {cd.error_phrase(e)}. Please try again.",
            label="/translate",
        )
        return

    # P9 §A: same shape as /summarize — a 32 000-character translation came out as
    # a 2048-character first message and died there.
    await cd.reply_to_interaction(
        interaction, translated,
        header=f"🌐 Translated to **{tgt}**:",
        label="/translate",
    )
