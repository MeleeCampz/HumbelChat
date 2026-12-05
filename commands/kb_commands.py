"""Knowledge-base commands — /upload_kb, /list_kb_docs, /sync_kb and /reindex_kb."""
from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, cast
import logging
import pathlib

import discord
import httpx

from bot_core import channel_delivery as cd
from kb.storage import (
    ALLOWED_EXTENSIONS,
    _infer_extension,
    list_kb_files_async,
    validate_upload_async,
)

log = logging.getLogger("bot.commands.kb")

# URL-upload guard: cap the bytes we will ever pull into memory.
UPLOAD_MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # matches storage.MAX_FILE_SIZE
UPLOAD_DOWNLOAD_TIMEOUT = 60.0  # seconds

#: Names listed per category in the /sync_kb report.  A regeneration touches a
#: large share of the KB, and the report used to join EVERY name into one
#: followup.send — over Discord's 2000-char cap, answered by a 400 nothing
#: caught, so a sync that had just worked appeared to fail (audit 2026-11-30).
_SYNC_REPORT_NAMES = 20


async def handle_upload_kb(
    interaction: discord.Interaction,       # Discord Interaction
    url: str | None = None,                 # remote URL → download
    attachment: discord.Attachment | None = None,  # discord.Attachment or None
    subfolder: str | None = None,           # optional subfolder
) -> None:
    """Upload a file directly to the local KB storage directory."""
    # Defer first — URL downloads can exceed Discord's 15 s interaction window.
    await interaction.response.defer()

    # --- step 1: get bytes ---
    if attachment is not None:
        fname = attachment.filename or "attachment"
        # Pre-read size guard (audit L6): Discord already reports the size —
        # reject oversized attachments from metadata instead of buffering the
        # whole file in memory before validate_upload_async checks it.
        if (attachment.size or 0) > UPLOAD_MAX_DOWNLOAD_BYTES:
            await cd.reply_to_interaction(
                interaction,
                f"⚠️ `{cd.echo(fname, 120)}` is too large: {attachment.size:,} bytes "
                f"(max {UPLOAD_MAX_DOWNLOAD_BYTES:,}).",
                label="/upload_kb",
            )
            return
        data = await attachment.read()
    elif url:
        # P1 #16: hardened fetch -- scheme/SSRF guard + streamed size cap.
        # (The old code did client.get() + resp.content, buffering the entire
        # body before the 20 MB check, with no file:// / internal-host guard.)
        from utils import url_fetch
        try:
            data = await url_fetch.fetch_url(
                url,
                max_bytes=UPLOAD_MAX_DOWNLOAD_BYTES,
                timeout=UPLOAD_DOWNLOAD_TIMEOUT,
            )
        except url_fetch.UnsafeUrlError as exc:
            await cd.reply_to_interaction(
                interaction,
                f"⚠️ URL not allowed: {cd.error_phrase(exc, own=True)}",
                label="/upload_kb",
            )
            return
        except url_fetch.UrlTooLargeError as exc:
            await cd.reply_to_interaction(
                interaction,
                f"⚠️ Remote file too large: {cd.error_phrase(exc, own=True)}",
                label="/upload_kb",
            )
            return
        except (httpx.HTTPError, asyncio.TimeoutError, OSError) as exc:
            # §D: the URL is the user's, the exception text is a transport's — and
            # a transport's text QUOTES THE URL BACK ("connect to
            # https://host/path?token=… failed"), so echoing both put the option in
            # the channel twice, the second time through a channel this command
            # cannot control. The URL is echoed once, clamped; the reason is the
            # class name, and the full text is in the log.
            log.warning("/upload_kb: download of %r failed: %s", url, exc)
            await cd.reply_to_interaction(
                interaction,
                f"⚠️ Failed to download `{cd.echo(url, 120)}`: {cd.error_phrase(exc)}",
                label="/upload_kb",
            )
            return
        fname = url.split("?")[0].split("/")[-1] or "remote_file"
    else:
        await cd.reply_to_interaction(
            interaction,
            "Please provide either a URL or file attachment for /upload_kb.",
            label="/upload_kb",
        )
        return

    # --- step 2–4: validate + write + index (shared with message uploads) ---
    try:
        dest, summary, indexed = await store_upload_bytes(data, filename=fname, subfolder=subfolder)
    except ValueError as exc:
        await cd.reply_to_interaction(
            interaction, f"Upload rejected: {cd.error_phrase(exc, own=True)}",
            label="/upload_kb",
        )
        return
    except FileNotFoundError as exc:
        await cd.reply_to_interaction(
            interaction, f"KB storage not found: {cd.error_phrase(exc, own=True)}",
            label="/upload_kb",
        )
        return

    index_note = "Indexed for search." if indexed else "⚠️ Not auto-indexed — run `/reindex_kb` to make it searchable."

    # --- step 5: reply with summary ---
    # §F: this used to read the file BACK off disk (up to the whole 20 MB the
    # guard above allows) to divide its length by CHUNK_TARGET, inside
    # `except Exception: pass` — a read that could only ever fail on a file this
    # code had just written, and whose failure silently dropped the chunk count.
    # summary["size"] is the byte count validate_upload_async already measured.
    approx_chunks_display = ""
    try:
        from config.settings import CHUNK_TARGET
        if CHUNK_TARGET:
            approx_chunks_display = f" (approx {summary['size'] // CHUNK_TARGET} chunks)"
    except Exception as exc:  # noqa: BLE001 — a display number must not fail an upload
        log.debug("kb: the chunk-count estimate was unavailable: %r", exc)

    await cd.reply_to_interaction(
        interaction,
        f"✅ **upload_kb** stored `{cd.echo(summary['name'], 120)}` ({summary['size']:,} bytes)\n"
        f"Location: ``{cd.echo(dest.name, 160)}``\n"
        f"Hash SHA256 prefix: ``{cd.echo(summary['sha256'], 64)}...``\n"
        f"Auto-chunked.{approx_chunks_display}\n"
        f"{index_note}",
        label="/upload_kb",
    )


async def store_upload_bytes(
    data: bytes,
    filename: str,
    subfolder: str | None = None,
) -> tuple[pathlib.Path, dict[str, Any], bool]:
    """Validate + write *data* into KB storage and auto-index it (#60 shared core).

    Returns ``(dest_path, summary, indexed)``.  Raises ``ValueError`` (upload
    rejected — see :func:`validate_upload_async`) or ``FileNotFoundError``
    (KB storage missing).  Callers decide how to report the error.
    """
    # P0 #4: the write + SHA-256 hash run in a worker thread so a large
    # upload can't freeze the event loop (gateway/typing).
    dest, summary = await validate_upload_async(data, filename=filename, kb_path=None, subfolder=subfolder)

    # Index the new document so RAG can find it immediately.
    indexed = False
    try:
        from kb.retrievers import update_kb_document
        indexed = await update_kb_document(dest)
    except Exception as exc:  # noqa: BLE001 — indexing must never kill the upload
        log.warning("Auto-index after upload failed for %s: %s", dest.name, exc)
    return dest, summary, indexed


async def handle_message_uploads(message: discord.Message) -> None:
    """#60: a plain message carrying file attachment(s) = /upload_kb without the slash.

    Users dropping long notes into the channel get the same treatment as a
    regular upload (validate → store under KB_PATH → auto-index), with the
    same summary reply.  Text alongside the files is ignored for storage
    (it is logged).  Mirrors /upload_kb's permission surface (ungated, like
    every other command on this personal bot).
    """
    channel = message.channel
    for attachment in message.attachments:
        fname = attachment.filename or "attachment"
        # #64: a plain message may carry non-text attachments (images, audio…)
        # with no upload intent — only KB-supported file types go through the
        # upload path; everything else is skipped silently (logged for
        # observability) instead of answering an unprompted "Upload rejected".
        if _infer_extension(fname) not in ALLOWED_EXTENSIONS:
            log.info(
                "Skipping non-KB attachment from %s: %s (%s)",
                message.author, fname, attachment.content_type,
            )
            continue
        if (attachment.size or 0) > UPLOAD_MAX_DOWNLOAD_BYTES:
            # §B/§C: the filename is the uploader's text, and this is a CHANNEL
            # message (not ephemeral) — a 255-character name (Discord's own limit)
            # made a 291-character reply Discord rejects, and a name containing
            # `@everyone` would have been sent unescaped on a path that carries no
            # mention policy at all.
            await channel.send(
                f"⚠️ `{cd.echo(fname, 160)}` is too large: {attachment.size:,} bytes "
                f"(max {UPLOAD_MAX_DOWNLOAD_BYTES:,}). Use `/upload_kb` with a URL instead."
            )
            continue
        data = await attachment.read()
        try:
            dest, summary, indexed = await store_upload_bytes(data, filename=fname)
        except ValueError as exc:
            # §B/§D: validate_upload's rejection sentence QUOTES THE FILENAME back
            # ("… but that extension is not supported: @everyone.md"), and this is
            # a channel message with no mention policy — the leak P6 §D closed in
            # the validator was still open at this caller.
            await channel.send(
                f"Upload rejected: **{cd.echo(cd.error_phrase(exc, own=True), 600)}**"
            )
            continue
        except FileNotFoundError as exc:
            await channel.send(
                f"KB storage not found: **{cd.error_phrase(exc, own=True)}**"
            )
            return
        index_note = ("Indexed for search." if indexed
                     else "⚠️ Not auto-indexed — run `/reindex_kb` to make it searchable.")
        log.info("Message upload from %s: %s -> %s", message.author, fname, dest.name)
        await channel.send(
            f"✅ Stored `{summary['name']}` ({summary['size']:,} bytes) like a regular upload\n"
            f"Location: ``{dest.name}``\n"
            f"Hash SHA256 prefix: ``{summary['sha256']}...``\n"
            f"{index_note}"
        )


def get_root_directories(kb_path: pathlib.Path) -> list[str]:
    """Return sorted list of subdirectory names at the root level.

    Hidden directories (dot-prefixed, e.g. .vector_index_cache) are
    internal state and never listed as KB folders.
    """
    if not kb_path.exists():
        return []
    dirs = []
    for entry in kb_path.iterdir():
        if entry.is_dir() and not entry.name.startswith("."):
            dirs.append(entry.name)
    return sorted(dirs)


async def handle_list_kb_docs(interaction: discord.Interaction,
                              subfolder_path: str | None = None) -> None:
    """List all documents in KB_PATH directory.

    If *subfolder_path* is given, recurses into that subfolder.
    Otherwise shows only root-level items (files + directories).
    """
    from config.settings import KB_PATH
    from kb.storage import kb_scan_root

    await interaction.response.defer()

    if subfolder_path:
        try:
            scan_root = kb_scan_root(KB_PATH, subfolder_path)
        except ValueError:
            await cd.reply_to_interaction(
                interaction,
                f"⚠️ That path is outside the knowledge base: {cd.echo(subfolder_path, 120)}",
                label="/list_kb_docs",
            )
            return
        # Subfolder view: recurse into that path (P0 #4: off the event loop)
        docs = await list_kb_files_async(KB_PATH, subfolder=subfolder_path, recursive=True)
        lines: list[str] = [
            f"**Knowledge Base** documents — `{cd.echo(subfolder_path, 160)}`",
            "📂 **Subdirectories:**",
        ]
        # Show nested directories within the subfolder (already confined to KB_PATH)
        subdirs = await asyncio.to_thread(get_root_directories, scan_root)
        for d in sorted(subdirs):
            lines.append(f"  📂 `{cd.echo(d, 160)}`")
    else:
        # Root view: show directories + root-level files only (P0 #4: off the event loop)
        docs = await list_kb_files_async(KB_PATH, subfolder=None, recursive=False)
        dirs = await asyncio.to_thread(get_root_directories, KB_PATH)
        lines = [
            "**Knowledge Base** documents",
            "📁 **Root directories:**",
        ]
        for d in sorted(dirs):
            lines.append(f"  📂 `{cd.echo(d, 160)}`")

    if not docs:
        lines.append("")
        lines.append("(no files found)")
        await cd.reply_to_interaction(interaction, "\n".join(lines), label="/list_kb_docs")
        return

    # --- unified file listing (same format for both views) ---
    section_label = "🔹 **Root files:**" if not subfolder_path else "📂 **Files:**"
    lines.append("")
    lines.append(section_label)
    for doc in docs[:30]:  # cap at 30
        # Coerce to the known runtime types: size is an int (bytes) and the
        # name/hash/date fields are str — the list_kb_files dict is typed
        # loosely as dict[str, str | int], so narrow here at the point of use.
        size_kb = int(doc["size"]) / 1024  # float; never a string (0-byte files valid)
        name = doc.get("name", doc.get("filename", "unknown"))
        sha8 = str(doc.get("sha256", "?"))[:8]
        date = str(doc.get("modified", "?"))[:10]
        lines.append(
            f"  • `{cd.echo(name, 160)}` — {size_kb:.1f} KB — {date} — sha:`{sha8}...`"
        )

    if len(docs) > 30:
        lines.append(f"\n… and {len(docs) - 30} more documents.")

    await cd.reply_to_interaction(interaction, "\n".join(lines), label="/list_kb_docs")


async def handle_reindex_kb(interaction: discord.Interaction) -> None:
    """Trigger reindexing of all files in the KB using the vector index."""
    from config.settings import KB_PATH

    kb_path = pathlib.Path(KB_PATH)
    await interaction.response.defer()

    # --- Phase 2: use persistent vector index (KBIndexStore) ---
    # P0 #1: rebuild in a SEPARATE KBIndexStore, then swap it into the
    # module singleton via replace_index_store().  The old code rebuilt a
    # throwaway store while the live RAG path kept serving the stale
    # in-memory singleton until the bot restarted.
    from kb.index import KBIndexStore
    from kb.retrievers import default_method, retrieve_kb_documents, replace_index_store

    strategy = default_method()
    msg_parts: list[str] = []

    # Progress message (#70, same pattern as /generate_image): edited per
    # phase AND it is the final answer — the finished result replaces the
    # last update in place: ONE message, live feedback preserved. A big KB
    # rebuild embeds thousands of chunks over minutes, so the embedding
    # phase reports throttled chunk counts instead of a frozen "Rebuilding…".
    # Annotated because discord.py's followup.send is typed loosely enough that mypy
    # infers None for the awaited result (same fix as /generate_image, P9 §G) — and
    # every progress update below is a .edit()/.delete() on it. Without the annotation
    # mypy reads progress_msg as None, which is the shape a real AttributeError would
    # take if the send ever returned nothing.
    progress_msg = cast(discord.WebhookMessage, await interaction.followup.send(
        "📚 Rebuilding the vector index… this can take a while on a big KB."
    ))

    async def _progress(text: str) -> None:
        try:
            await progress_msg.edit(content=text)
        except Exception as exc:  # noqa: BLE001 — progress must never fail the reindex
            log.debug("progress update failed: %s", exc)

    async def _cleanup() -> None:
        try:
            await progress_msg.delete()
        except Exception as exc:  # noqa: BLE001 — cosmetic only
            log.debug("progress cleanup failed: %s", exc)

    state = {"last_done": -1, "last_t": 0.0}
    loop = asyncio.get_running_loop()

    def _embed_progress(done: int, total: int) -> Coroutine[Any, Any, None] | None:
        # Returns a coroutine for the embedder to await (it is called from a sync
        # callback), or None when the throttle says no edit is needed.
        # Throttle Discord edits (~5/5 s per channel): update on the final
        # batch, every ~1/30th of the build, or at most once per 5 s.
        now = loop.time()
        step = max(1, total // 30)
        if not (
            done == total
            or (done - state["last_done"]) >= step
            or (now - state["last_t"]) >= 5.0
        ):
            return None
        state["last_done"] = done
        state["last_t"] = now
        # _embed_progress is a sync callback — hand back the edit coroutine;
        # the embedder's _emit_progress awaits it.
        return _progress(f"📚 Embedding {done:,}/{total:,} chunks…")

    try:
        store = KBIndexStore(kb_path)
        idx = await store.load(force_rebuild=True, on_batch=_embed_progress)

        if idx is None or idx.is_empty():
            # Index didn't build — check why (no KB files? no embedding backend?).
            # The old singleton keeps serving (its cache was only dropped for
            # this throwaway store), so the bot degrades to "old index +
            # keyword fallback" rather than going dark.
            docs = await list_kb_files_async(kb_path, recursive=True)
            msg_parts.append("❌ Vector index could not be built.")
            msg_parts.append(f"KB has {len(docs)} file(s) but 0 chunks.")
        else:
            # Swap the rebuilt store into the singleton BEFORE the sanity test
            # so the sanity check validates the index RAG will actually serve.
            replace_index_store(store, kb_path)

            doc_count = idx.count()
            msg_parts.append(f"✅ Successfully rebuilt the vector index for **{kb_path}**.")
            msg_parts.append(f"   • **{doc_count:,}** chunk(s) indexed")
            msg_parts.append(f"   • Strategy: `{strategy}`")

            await _progress("🔍 Sanity-checking retrieval…")
            # Quick sanity test — does retrieval actually work?
            try:
                sample_query = "test"
                results = await retrieve_kb_documents(sample_query, kb_path, strategy=strategy, top_n=3)
                if results:
                    msg_parts.append(f"   • Retrieval test: {len(results)} document(s) found")
                else:
                    msg_parts.append("   • ⚠️ Retrieval returned 0 documents for a sample query")
            except Exception as re:
                msg_parts.append(
                    f"   • ⚠️ Retrieval sanity check failed: {cd.error_phrase(re)}"
                )

    except Exception as e:
        log.error("Reindexing failed: %s", e, exc_info=True)
        msg_parts = [f"❌ Failed to reindex KB: {cd.error_phrase(e)}"]

    # Final result IN PLACE on the progress message; only if that edit fails
    # does it degrade — and it degrades OUTSIDE the interaction, not onto a
    # fresh follow-up.
    # A big KB rebuild embeds thousands of chunks over minutes (1070 files in
    # data/knowledge), and a follow-up is only valid while the interaction's
    # webhook token lives (15 min from the INTERACTION): the progress edits and
    # the fresh follow-up die together, so the finished report was undeliverable
    # by design — and that send was not even wrapped, so it raised (audit
    # 2026-11-30).  An ordinary channel message has no such window.
    text = "\n".join(msg_parts)
    parts = cd.message_parts(text)
    try:
        await progress_msg.edit(content=parts[0])
        edited = True
    except Exception as exc:  # noqa: BLE001 — degrade to a plain channel message
        log.warning("final in-place edit failed (%s) — posting the report as a channel message", exc)
        edited = False
    if edited and len(parts) > 1:
        # An EDIT carries one message's worth of text. The rest of a long report
        # has to leave as ordinary messages, or the report is silently truncated
        # at 2000 characters on the one command that reports the whole KB. Each
        # tail part is posted as itself, so its [i/n] counter stays true.
        log.info("/reindex_kb: report is %d characters — part 1 edited in place, %d part(s) posted",
                 len(text), len(parts) - 1)
        for extra in parts[1:]:
            if not await cd.post_outside_interaction(interaction, extra, label="/reindex_kb"):
                log.error("/reindex_kb: part %r of the report could not be posted", extra[:20])
                break
    if not edited:
        if not await cd.post_outside_interaction(interaction, text, label="/reindex_kb"):
            log.error("/reindex_kb: the finished report could not be posted to channel %s — "
                      "the rebuild itself is on disk and live, check the index with /sync_kb",
                      getattr(interaction, "channel_id", None))
        await _cleanup()


async def handle_sync_kb(interaction: discord.Interaction) -> None:
    """Re-index only files that changed on disk (new, renamed, edited, deleted).

    Unlike /reindex_kb this never re-embeds unchanged files, so it is fast and
    cheap — use it after dropping/renaming documents into the KB folder by
    hand (i.e. not via /upload_kb, which auto-indexes its own files).
    """
    await interaction.response.defer()

    from kb.retrievers import sync_kb_store

    try:
        idx, report = await sync_kb_store()
    except Exception as e:
        log.error("KB sync failed: %s", e, exc_info=True)
        # §D: a sync failure is an OSError / embedder / sqlite error, and its text
        # carries a filesystem path or a backend response. The traceback is logged
        # above; the channel gets the class name.
        await cd.reply_to_interaction(
            interaction, f"❌ KB sync failed: {cd.error_phrase(e)}", label="/sync_kb",
        )
        return

    changed = report.get("changed_count", 0)
    if changed == 0:
        await interaction.followup.send(
            "✅ Nothing to do — the index already matches the KB folder."
        )
        return

    lines: list[str] = [f"🔄 **KB sync** — re-indexed **{changed}** file(s)."]

    # Every name list is capped (audit 2026-11-30): a book_collection
    # regeneration touches a large share of the 1070 KB files, and the report
    # used to join ALL of them into one followup.send — over Discord's 2000-char
    # cap, answered with a 400 that nothing caught, so a sync that had just
    # worked appeared to fail.  A list of 300 file names is not readable in
    # Discord either: say how many, keep a window of names, and count the rest.
    cap = _SYNC_REPORT_NAMES

    def _overflow(names: list[str]) -> None:
        extra = len(names) - cap
        if extra > 0:
            lines.append(f"  … and {extra} more (see the KB folder / /reindex_kb)")

    added = report.get("added", [])
    for name in added[:cap]:
        lines.append(f"  🆕 added: `{name}`")
    _overflow(added)
    renamed = report.get("renamed", [])
    for old, new in renamed[:cap]:
        lines.append(f"  🔁 renamed: `{old}` → `{new}`")
    _overflow(renamed)
    changed_names = report.get("changed", [])
    for name in changed_names[:cap]:
        lines.append(f"  ✏️ changed: `{name}`")
    _overflow(changed_names)
    removed = report.get("removed", [])
    for name in removed[:cap]:
        lines.append(f"  🗑️ removed from index: `{name}`")
    _overflow(removed)

    count = idx.count() if idx is not None else 0
    lines.append(f"\nIndex now has **{count:,}** chunk(s).")
    if report.get("failed"):
        failed = report["failed"]
        lines.append(
            "⚠️ Some files could not be embedded (backend may be down): "
            + ", ".join(f"`{n}`" for n in failed[:cap])
            + (f" … and {len(failed) - cap} more" if len(failed) > cap else "")
            + " — run again or use `/reindex_kb`."
        )

    # Hard ceiling on top of the caps: the report is sent in Discord-sized pieces,
    # so an unexpectedly huge diff can never fail the send. P9 §G: this used to be
    # the command's own 1990 constant plus its own split-and-number loop — the same
    # three lines as two other commands, with a cap the delivery surface already
    # publishes.
    await cd.reply_to_interaction(
        interaction, "\n".join(lines), label="/sync_kb",
    )
