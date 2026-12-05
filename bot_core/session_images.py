"""Automatic session-highlight images (#69) — key-moment art after /end_session.

Spawned as a tracked background task from ``commands.session_commands``
(``spawn_tracked_task``).  Flow:

1. select up to ``SESSION_IMAGE_MAX_MOMENTS`` key moments from the session's
   record (chat backend — WHILE the 4070 is still in rag mode);
2. prepare ALL prompts first, through the existing rewrite pipeline
   (:func:`bot_core.images.prepare_prompt` — KB tools ground campaign
   specifics, Visual Anchors verbatim) — still in rag mode: the rewrite's
   KB tools include the reranker, which the mode switch takes offline;
3. paint the whole batch in ONE image-mode window
   (:func:`bot_core.images.generate_images`: switch once → paint ×N → switch
   back to rag mode once); chat runs on its own card throughout — no AI-slot
   hold is needed;
4. post each painted moment to the ending channel as a captioned image and
   archive it under the vault's ``Images/`` folder (sibling of the session
   log dir) as ``Session_NN_moment-<i>.webp`` — the vault image convention
   (see the vault ``index.md``) — embedding it in the session's ``notes.md``
   under a ``## Momente`` section. PNG is kept when webp conversion is
   unavailable (no Pillow).

This module NEVER raises — every failure degrades to a friendly channel
message or a log line, and progress display is best-effort (a broken callback
never fails the work).
"""
from __future__ import annotations

import io
import json
import logging
import pathlib
import re
import unicodedata
from collections.abc import Coroutine
from typing import Any

import discord

from bot_core import image_records
from bot_core import images as I
from bot_core.ai_client import _make_client, _validate_model, complete_text
from bot_core.channel_delivery import (
    ChannelNotDeliverableError,
    get_bot,
    resolve_channel,
)
from bot_core.history import get_active_char_key
from bot_core.sessions import (
    SESSION_DOCS_BUDGET,
    embed_moment_image,
    session_documents_text,
    session_has_recorded_content,
    session_images_dir,
    session_number_from_folder,
)
from config.characters import get_character
from config.settings import (
    SESSION_IMAGES,
    SESSION_IMAGES_PROMPT,
    SESSION_IMAGE_MAX_MOMENTS,
    SUMMARY_CALL_MAX_TOKENS,
)

log = logging.getLogger("bot.session_images")


# ── Gates ────────────────────────────────────────────────────────────────

def will_generate(session: dict[str, Any], channel_id: int | None) -> bool:
    """/end_session gate: should highlight generation start for this session?

    Feature enabled + an image model configured + a known ending channel +
    something actually recorded (notes, documents or a merged log).

    "Something recorded" is answered by :func:`bot_core.sessions.session_has_recorded_content`
    — names and sizes only.  It used to call the whole document assembly just to
    look at ``[1]`` of its result: a 60 000-char read of every attachment and
    transcript, on the command's own thread AND again inside the background task,
    before a single GPU decision had been made (P5 §4).
    """
    if not SESSION_IMAGES:
        return False
    if not I.image_gen_configured():
        return False
    if not channel_id:
        return False
    return session_has_recorded_content(session)


def _selection_prompt() -> str:
    """The key-moment selection prompt (env override, else the default)."""
    base = SESSION_IMAGES_PROMPT.strip() or None
    if base is None:
        from config.settings import DEFAULT_SESSION_IMAGES_PROMPT
        base = DEFAULT_SESSION_IMAGES_PROMPT
    return base


# ── Selection ────────────────────────────────────────────────────────────

def _parse_moments(raw: str, max_moments: int | None = None) -> list[dict[str, str]] | None:
    """Parse the model's JSON array into ``[{title, scene}]``.

    Tolerant on purpose: strips code fences, tolerates prose around the
    array, accepts bare strings (used as the scene), drops empty entries and
    truncates to *max_moments*.  Returns None when nothing usable remains.
    """
    limit = max_moments or SESSION_IMAGE_MAX_MOMENTS
    text = (raw or "").strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    moments: list[dict[str, str]] = []
    for item in data[:limit]:
        if isinstance(item, dict):
            title = str(item.get("title") or "").strip()
            scene = str(item.get("scene") or "").strip()
        elif isinstance(item, str):
            title, scene = "", item.strip()
        else:
            continue
        if scene:
            moments.append({"title": title or scene[:60], "scene": scene})
    return moments or None


async def _select_moments(
    session: dict[str, Any],
    guild_id: int | None,
    channel_id: int | None,
) -> list[dict[str, str]] | None:
    """Pick the session's key moments via ONE chat-model call (resident model).

    Returns a list of ``{title, scene}`` dicts, or None when no usable
    selection could be made (no model, backend error, unparseable output).
    """
    char = get_character(get_active_char_key(guild_id, channel_id))
    # `or ""` and not `or DEFAULT_MODEL`: config.settings.DEFAULT_MODEL is
    # `str | None`, and _validate_model promises a str round-trip. An empty model name
    # already means "no model to select with" — the `if not model:` below returns None,
    # which is this function's documented answer for that case (P14 §E).
    model = await _validate_model(
        _make_client(), (char.model if (char and char.model) else "").strip()
    )
    if not model:
        log.warning("no model available for highlight selection — skipping")
        return None

    docs_text, doc_names = session_documents_text(session)
    notes = session.get("notes", [])
    notes_text = "\n".join(f"- {text}" for _ts, text in notes[-50:]) or "(no notes)"
    source_listing = ", ".join(doc_names) if doc_names else "(none)"
    parts = [
        f"Session name: {session.get('name') or '(untitled)'}",
        "",
        "## Session files",
        source_listing,
        docs_text or "(none)",
        "",
        "## Session notes",
        notes_text,
    ]
    merged = session.get("merged_log")
    if merged:
        parts += ["", "## Merged session log (canonical narrative)", str(merged)[:SESSION_DOCS_BUDGET]]

    try:
        raw = await complete_text(
            _make_client(),
            model=model,
            messages=[
                {"role": "system", "content": _selection_prompt()},
                {"role": "user", "content": "\n".join(parts)},
            ],
            temperature=0.3,
            max_tokens=max(0, SUMMARY_CALL_MAX_TOKENS) or None,
            reasoning_effort="low",
        )
    except Exception as e:  # noqa: BLE001 — selection is best-effort
        log.error("highlight selection call failed: %s", e, exc_info=True)
        return None

    moments = _parse_moments(raw)
    if not moments:
        log.warning("highlight selection returned no usable moments (%d chars): %.120s",
                    len(raw or ""), raw or "")
    return moments


# ── Delivery helpers ─────────────────────────────────────────────────────

def _to_webp(png: bytes) -> bytes | None:
    """Convert a painted PNG to webp (vault images are webp); None when the
    bytes are not a real image or Pillow is unavailable."""
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(png))
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=92)
        return buf.getvalue()
    except Exception:  # noqa: BLE001 — conversion is a nicety, never a failure
        return None


#: Moment-title slug length cap in the archived filename (short on purpose —
#: the vault filename should read like a label, not like the prompt).
_TITLE_SLUG_MAX = 40


def _slugify_title(title: str) -> str:
    """Filesystem/Obsidian-safe slug of a moment title (``"Bubo's Miracle" →
    ``bubo_s_miracle``); keeps each language's letters, folds everything else
    to underscores. Empty slug = the moment keeps its bare ``moment-<i>`` name."""
    t = unicodedata.normalize("NFKC", title or "").strip().lower()
    t = re.sub(r"\W+", "_", t).strip("_")
    return t[:_TITLE_SLUG_MAX].rstrip("_")


def _archive(
    session: dict[str, Any], index: int, png: bytes, title: str = ""
) -> tuple[bytes, str] | None:
    """Persist a painted moment to the vault Images/ folder as
    ``Session_NN_moment-<i>_<title-slug>.webp`` (png when webp is unavailable —
    the short moment title, NOT the prompt, is what the vault filename and the
    embed carry) and embed it in the session notes.md.

    Returns the archived ``(bytes, filename)`` — the SAME bytes/filename are
    posted to Discord, so the vault copy and the posted file match.  A failure
    is a log line only (returns None) — the caller still posts the original PNG.

    Guards EVERYTHING, not just ``OSError`` (P5 §3): the embed step reaches for
    ``session["file"]`` and the folder for ``session["dir"]``, and this runs
    inside a loop that had to deliver the remaining moments — one KeyError used
    to abort the whole delivery and throw away images that were already painted.
    """
    try:
        where = session.get("dir") or (
            str(pathlib.Path(session["file"]).parent) if session.get("file") else "")
        if not where:
            log.warning("session %r has no folder to archive highlight %d into",
                        session.get("name"), index)
            return None
        images_dir = session_images_dir(where)
        images_dir.mkdir(parents=True, exist_ok=True)
        num = session_number_from_folder(pathlib.Path(where).name)
        stem = f"Session_{num}" if num else f"session-{session.get('id', 'unknown')}"
        webp = _to_webp(png)
        data, ext = (webp, "webp") if webp is not None else (png, "png")
        slug = _slugify_title(title)
        moment = f"moment-{index}" + (f"_{slug}" if slug else "")
        filename = f"{stem}_{moment}.{ext}"
        (images_dir / filename).write_bytes(data)
        try:
            embed_moment_image(session, filename)
        except Exception as e:  # noqa: BLE001 — the vault file exists; the note did not take it
            log.warning("highlight %s archived but not embedded in the notes of %r: %s",
                        filename, session.get("name"), e)
        return data, filename
    except Exception as e:  # noqa: BLE001 — one bad archive must not lose the batch
        log.warning("could not archive highlight image %d for session %r: %s",
                    index, session.get("name"), e)
        return None


async def _safe_send(chan: Any, text: str) -> None:
    """Best-effort channel send — a delivery failure is logged, never raised."""
    if chan is None:
        return
    try:
        await chan.send(text)
    except Exception as e:  # noqa: BLE001 — progress/delivery must not fail the work
        log.warning("highlight message send failed: %s", e)


# ── Orchestration ────────────────────────────────────────────────────────

async def _paint_batch(
    prompts: list[str],
    chan: Any,
    name: str,
    records: list["image_records.ImageRecord | None"] | None = None,
) -> list[bytes | Exception]:
    """Paint every prepared prompt in ONE image-mode window, with live progress.

    Posts a progress message to the channel (when reachable), edits it per
    phase, then deletes it.  generate_images switches the 4070 into image
    mode once and back to rag mode once around the whole batch.
    Returns one entry per prompt: PNG bytes or the ImageGenError that killed
    it (a single failure never aborts the rest).
    """
    # ONE announcement/progress message, edited in place per phase and
    # deleted once the batch is done (kept as a reference so it can be).
    progress: Any = None
    if chan is not None:
        try:
            progress = await chan.send(
                f"🎨 Painting highlights of **{name}** — {len(prompts)} moment(s). "
                "Switching the GPU to image mode…"
            )
        except Exception as e:  # noqa: BLE001
            log.warning("highlight progress message failed: %s", e)

    def _on_phase(phase_name: str) -> Coroutine[Any, Any, None] | None:
        if progress is None:
            return None
        if phase_name == "loading":
            text = "📖 Loading the image model…"
        elif phase_name.startswith("painting"):
            frac = phase_name.split(maxsplit=1)[1] if " " in phase_name else ""
            text = f"🖌️ Painting {frac}…"
        else:
            return None

        async def _edit() -> None:
            try:
                await progress.edit(content=text)
            except Exception as e:  # noqa: BLE001 — progress must never kill the batch
                log.debug("highlight progress edit failed: %s", e)

        return _edit()

    results: list[bytes | Exception]
    try:
        results = await I.generate_images(prompts, on_phase=_on_phase, records=records)
    except (I.ImageGenError, I.OpenAIError) as e:
        # A failed MODE switch (or backend outage) kills the whole batch —
        # report it per moment so delivery degrades to friendly lines instead
        # of the background task dying.
        log.error("highlight painting window failed: %s", e, exc_info=True)
        results = [e] * len(prompts)

    if progress is not None:
        try:
            await progress.delete()
        except Exception as e:  # noqa: BLE001
            log.debug("highlight progress delete failed: %s", e)
    return results


async def _run_highlights(
    session: dict[str, Any],
    chan: Any,
    guild_id: int | None,
    channel_id: int | None,
) -> None:
    name = session.get("name") or "(untitled)"

    # 1) Select key moments — chat backend, rag mode still live.
    moments = await _select_moments(session, guild_id, channel_id)
    if not moments:
        await _safe_send(chan, f"🎨 No clear key moments to paint for **{name}** — nothing generated.")
        return

    # 2) Prepare ALL prompts first — rag mode still live (KB tools + rerank).
    #    Keyed to the channel the highlights are being posted to, so moment N's
    #    plan is visible to moment N+1 (the same party in the same session).
    #    Every moment KEEPS its own entry, including one whose rewrite came
    #    back empty: dropping it from `prompts` and zipping the results back
    #    onto `moments` (the old shape) shifted every later image onto the wrong
    #    title, the wrong caption and the wrong archive number (P5 §2).
    #    A cast past the frame ceiling comes back as SEVERAL prompts for one
    #    moment (1/2, 2/2); each becomes its own entry so the caption, archive
    #    number and failure line stay attached to the right picture.
    prepared: list[tuple[int, dict[str, str], str, image_records.ImageRecord]] = []
    for index, moment in enumerate(moments, 1):
        head = moment["title"]
        text = (f"{head}\n{moment['scene']}" if head else moment["scene"]).strip()
        channel = ((guild_id, channel_id)
                   if guild_id is not None and channel_id is not None else None)
        record = image_records.begin(request=text, source="session", channel=channel)
        frames = await I.prepare_frames(text, memory_key=(guild_id, channel_id),
                                        record=record)
        if not frames:
            # An empty answer keeps its placeholder entry (see the note above):
            # dropping the moment shifts every later caption and archive number.
            frames = [""]
        for part, frame_prompt in enumerate(frames, 1):
            label = moment if len(frames) == 1 else {
                **moment,
                "title": (f"{moment['title']} ({part}/{len(frames)})"
                          if moment["title"] else f"frame {part}/{len(frames)}")}
            prepared.append((index, label, frame_prompt or "", record))
    prompts = [prompt for _, _, prompt, _rec in prepared if prompt]
    if not prompts:
        await _safe_send(chan, f"🎨 The selected moments for **{name}** came out empty — nothing generated.")
        return

    # 3) Paint the whole batch in ONE image-mode window (switch back follows).
    results = await _paint_batch(
        prompts, chan, name,
        records=[rec for _, _, prompt, rec in prepared if prompt])

    # 4) Deliver: one captioned image per success; a line for each failure.
    #    _paint_batch answers one entry per prompt IN PROMPT ORDER, so the
    #    pairing walks `prepared` (which holds the dropped moments) instead of
    #    zip(moments, results) — that zip mislabels everything after a drop.
    failures: list[str] = []
    answers = iter(results)
    for index, moment, prompt, _record in prepared:
        result = next(answers) if prompt else None
        if not isinstance(result, bytes):
            reason = str(result)[:80] if prompt else "its prompt came out empty"
            failures.append(f"**{moment['title']}** ({reason})")
            continue
        archived = _archive(session, index, result, moment["title"])
        if archived is not None:
            data, filename = archived
        else:
            data = result
            filename = f"session-{session.get('id', 'unknown')}-moment-{index}.png"
        if chan is not None:
            try:
                await chan.send(
                    f"🎨 {moment['title']}",
                    file=discord.File(io.BytesIO(data), filename=filename),
                )
            except Exception as e:  # noqa: BLE001 — archived on disk regardless
                log.warning("highlight image %d send failed: %s", index, e)

    if len(results) and not any(isinstance(r, bytes) for r in results):
        await _safe_send(
            chan,
            f"⚠️ None of the highlights for **{name}** could be painted — "
            "the image backend may be down. Try `/generate_image` manually later.",
        )
    elif failures:
        await _safe_send(chan, "⚠️ Could not paint: " + "; ".join(failures))


async def generate_session_highlights(
    session: dict[str, Any],
    channel_id: int | None,
    guild_id: int | None = None,
) -> None:
    """Paint an ended session's key moments into its ending channel.

    Entry point for the background task — NEVER raises.  When the channel
    itself is undeliverable the images are still generated and archived to
    disk (loud log), so a delivery hiccup never wastes the paint time.
    """
    if not will_generate(session, channel_id):
        return
    # will_generate() refuses a falsy channel_id, so the int() below has something to
    # prove. Said in code rather than left to mypy to infer from another function's
    # body: if that gate ever stops refusing None, this is a TypeError inside a
    # background task that is documented NEVER to raise (P14 §E).
    if channel_id is None:
        return

    name = session.get("name") or "(untitled)"
    chan: Any = None
    try:
        chan, _via = await resolve_channel(get_bot(), int(channel_id))
    except ChannelNotDeliverableError as e:
        log.error("highlight channel %s undeliverable — images will only be archived to disk: %s",
                  channel_id, e, exc_info=True)

    try:
        await _run_highlights(session, chan, guild_id, channel_id)
    except Exception as e:  # noqa: BLE001 — background task must never raise
        log.exception("session highlight images failed for %r: %s", name, e)
        await _safe_send(
            chan,
            f"⚠️ The session highlights for **{name}** ran into a problem "
            f"({e.__class__.__name__}) — nothing was lost, the session record is intact.",
        )
