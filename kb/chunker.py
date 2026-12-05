"""Smart document chunking for KB vector search.

Splits KB documents into semantically coherent chunks by:
1. Full document strategy for small files (≤ MAX_CHUNK_SIZE) — preserves context
2. Smart header-based splitting with min-size merging for larger docs
3. Adaptive paragraph boundaries as fallback with structural awareness

Usage
-----
    from kb.chunker import Chunker

    chunks = await Chunker.split_file("path/to/doc.md")
    # Returns: list[ChunkInfo] with metadata + content

"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import pathlib
import re
from dataclasses import dataclass

from config.settings import KB_INDEX_MAX_FILE_BYTES

logger = logging.getLogger("kb.chunker")


@dataclass
class ChunkInfo:
    """A single semantic chunk extracted from a KB document."""
    display_name: str
    source_file: str  # original filename
    section_path: str  # hierarchical path like "Chapter 1 -> Section A"
    content: str
    header_hash: str = ""  # hash of header text for deduplication


# ── HTML table → plain text ───────────────────────────────────────────────
# The SRD KB is full of HTML <table> blocks (armor/weapon tables, monster stat
# blocks, class progression). Raw markup is embedding noise: tag tokens dilute
# the real content and item names ("Chain Mail", "Goblin") never appear as
# clean tokens for BM25. Converting tables to plain text BEFORE chunking makes
# both dense and lexical retrieval substantially stronger (measured: armor
# lookups 0.47 → 0.56+ cosine, see docs/internal/RAG_ANALYSIS_2026-09-27.md).
_TABLE_RE = re.compile(r"<table.*?</table>", re.S | re.I)
_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_CELL_RE = re.compile(r"<t[hd][^>]*>(.*?)</t[hd]>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")


def _cell_text(cell_html: str) -> str:
    """Strip tags from one cell and collapse whitespace."""
    return re.sub(r"\s+", " ", _TAG_RE.sub("", cell_html)).strip()


def _table_to_plain_text(table_html: str) -> str:
    """Render one HTML table as plain text lines.

    - A header row (cells made of <th>) becomes a single ``Columns: a, b, c``
      legend line (skipped when it carries no labels).
    - Body rows become ``cell1 | cell2 | ...`` with empty cells dropped.
    - Single-cell rows spanning columns (category separators like
      ``Light Armor (...)``) are kept as ``[label]`` so the grouping survives.
    """
    lines: list[str] = []
    for row_html in _TR_RE.findall(table_html):
        cells = [_cell_text(c) for c in _CELL_RE.findall(row_html)]
        non_empty = [c for c in cells if c]
        if not non_empty:
            continue
        # A colspan single-cell <th> row is a category separator, not a legend.
        is_header_row = (
            "<th" in row_html.lower()
            and "<td" not in row_html.lower()
            and "colspan" not in row_html.lower()
        )
        if is_header_row:
            lines.append("Columns: " + ", ".join(non_empty))
        elif len(non_empty) == 1 and 'colspan' in row_html.lower():
            lines.append(f"[{non_empty[0]}]")
        else:
            lines.append(" | ".join(non_empty))
    return "\n".join(lines)


def html_tables_to_plain_text(content: str) -> str:
    """Replace every HTML table in *content* with a plain-text rendering."""
    if "<table" not in content.lower():
        return content
    return _TABLE_RE.sub(lambda m: _table_to_plain_text(m.group(0)), content)


# ── Session-note dedup (#75) ─────────────────────────────────────────────────
# A session notes.md (bot_core/sessions.py) carries three layers: the user's
# live `## Notes` bullets, the end-of-session `## Overview`, and — when the
# session ended with a successful merge — the canonical
# `## Session Log (combined from all uploads — AI-merged)`, which by design
# "replaces the mechanical full-text copy" and is "the de-duplicated
# combination of all uploads".  Once that canonical log exists the raw
# `## Notes` region is DUPLICATE RAG content (the same events appear once
# merged + once raw), so it is stripped before chunking for merged files.
# Active sessions (no merged log yet) and sessions that ended WITHOUT a
# merge keep their notes as primary content — the strip triggers only on
# the canonical merged-log header, never on path or file name.
CANON_SESSION_LOG_RE = re.compile(r"^## Session Log \(combined", re.M)
SESSION_NOTES_HEADER_RE = re.compile(r"^## Notes[ \t]*$", re.M)
_NEXT_TOP_HEADER_RE = re.compile(r"^#{1,2}[ \t]", re.M)


def strip_merged_session_notes(content: str) -> str:
    """Drop the superseded `## Notes` region from a merged session file.

    No-op for every file without the canonical merged-log header (books,
    rules, active session notes, unmerged ended sessions).  Only a `## Notes`
    header that sits BEFORE the canonical log header is stripped — a `## Notes`
    subsection inside the merged log body (possible when a session had no live
    notes) is left intact.  The H2 region from `## Notes` up to the next H1/H2
    header is removed; sub-headings inside Notes (H3+) go with it.
    """
    m = SESSION_NOTES_HEADER_RE.search(content)
    if m is None:
        return content
    canon = CANON_SESSION_LOG_RE.search(content)
    if canon is None or m.start() > canon.start():
        return content
    nxt = _NEXT_TOP_HEADER_RE.search(content, m.end())
    end = nxt.start() if nxt else len(content)
    return content[:m.start()].rstrip() + "\n" + content[end:].lstrip("\n")


class Chunker:
    """Split documents into semantic chunks for better embedding quality.

    Uses Full Document strategy for small files and Smart Header Splitting with
    minimum-size merging for larger docs to prevent tiny, semantically broken chunks.
    HTML tables are converted to plain text first (see ``html_tables_to_plain_text``)
    so embeddings/BM25 see item names and values instead of markup.
    """

    MIN_CHUNK_SIZE = 80   # chars — below this, merge with neighbor
    MAX_CHUNK_SIZE = 7500  # chars — never exceed embedder context safety margin (2048 tokens)
    # P6 #3: the source-file cap is ONE settings knob shared with kb.index's walk,
    # kb.reader's keyword reader and kb.storage.validate_upload. It used to be a
    # literal here, another literal there — and no cap at all in kb.index's
    # whole-file fallback, which is the hole a 1–20 MB upload fell through.
    MAX_SOURCE_FILE_BYTES = KB_INDEX_MAX_FILE_BYTES
    # A "full document" chunk must obey the same embedder budget as split
    # chunks — a 7500-8000 char file used to stay intact and silently exceed
    # the 2048-token embedder window (code review §2.3).  Existing caches are
    # keyed by SOURCE-FILE hash (P2 #19), so lowering this never invalidates
    # unchanged files; only re-ingested ones re-chunk.
    FULL_DOC_CHAR_LIMIT = MAX_CHUNK_SIZE
    HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    @classmethod
    async def split_file(
        cls,
        file_path: str | pathlib.Path,
    ) -> list[ChunkInfo]:
        """Split a single file into semantic chunks.

        Parameters
        ----------
        file_path : Path to the file to chunk.

        Returns
        -------
        List of ``ChunkInfo`` objects representing semantically coherent sections.

        The (blocking) read + regex pass runs in a worker thread — P0 #4:
        chunking a large document on the event loop froze the whole bot.
        """
        return await asyncio.to_thread(cls.split_file_sync, file_path)

    @classmethod
    def split_file_sync(
        cls,
        file_path: str | pathlib.Path,
    ) -> list[ChunkInfo]:
        """Synchronous chunking core — call via :meth:`split_file` (or
        ``asyncio.to_thread``) from async code.
        """
        root = pathlib.Path(file_path)
        if not root.exists():
            return []

        try:
            if root.stat().st_size > cls.MAX_SOURCE_FILE_BYTES:
                logger.warning(
                    "Skipping %s — larger than the %s-byte KB index cap",
                    root.name, f"{cls.MAX_SOURCE_FILE_BYTES:,}",
                )
                return []
        except OSError:
            return []

        content_text = root.read_bytes().decode("utf-8", errors="replace")
        if not content_text:
            return []
        # A vault file edited on Windows arrives with CRLF line endings. Every `^...$`
        # anchor below then misses: `$` matches only before `\n`, never before `\r`. The
        # session-note strip (below) silently no-op'd on such a file — measured on the host
        # 2026-12-04, `test_merged_file_drops_the_superseded_notes_region` (suite312b.log):
        # `## Notes[ \t]*$` never matched `## Notes\r`, so the superseded notes region stayed
        # and reached RAG twice, which is the whole duplication #75 exists to stop. Normalise
        # once, here, so every downstream line anchor sees the line the author wrote.
        content_text = content_text.replace("\r\n", "\n").replace("\r", "\n")

        # Convert HTML tables to plain text before any splitting strategy runs,
        # so every chunk (header/paragraph/adaptive) embeds clean item data.
        content_text = html_tables_to_plain_text(content_text)

        # Session-note dedup (#75): for merged session files the raw
        # `## Notes` region is superseded by the canonical merged log —
        # strip it so it never becomes chunks duplicating that log.
        content_text = strip_merged_session_notes(content_text)

        source_name = root.name
        display_name = _normalize_display_name(root, source_name)

        # 1. Full Document Strategy: files ≤ FULL_DOC_CHAR_LIMIT stay intact to
        # preserve semantic context (kept ≤ MAX_CHUNK_SIZE — see §2.3 note above)
        if len(content_text) <= cls.FULL_DOC_CHAR_LIMIT:
            logger.debug("File %s (%d chars): full document", source_name, len(content_text))
            return [
                ChunkInfo(
                    display_name=display_name,
                    source_file=source_name,
                    section_path="Full Document",
                    content=content_text.strip(),
                    header_hash="",
                )
            ]

        chunks: list[ChunkInfo] = []

        # 2. Smart Header Splitting with Minimum-Size Merging
        header_chunks = cls._split_by_headers(content_text, display_name, source_name)
        if header_chunks:
            chunks.extend(header_chunks)

        # 3. Fallback to adaptive chunking if no headers found
        if not chunks:
            chunks.extend(cls._split_adaptive(content_text, display_name, source_name))

        # Hard-cap enforcement (code review §2.3): the paragraph/recursive/adaptive
        # splitters can each leave a single oversized block (one giant paragraph,
        # one long line, a short-but-wide headerless file), and an oversized chunk
        # silently truncates at the 2048-token embedder.  Re-run oversized pieces
        # through _hard_split; a no-op for every strategy that already respects
        # the cap (header splitting does).
        capped: list[ChunkInfo] = []
        for c in chunks:
            if len(c.content) <= cls.MAX_CHUNK_SIZE:
                capped.append(c)
                continue
            for piece in cls._hard_split(c.content):
                capped.append(
                    ChunkInfo(
                        display_name=c.display_name,
                        source_file=c.source_file,
                        section_path=c.section_path,
                        content=piece,
                        header_hash=c.header_hash,
                    )
                )
        chunks = capped

        logger.debug("File %s (%d chars): produced %d chunk(s)", source_name, len(content_text), len(chunks))
        return chunks

    @classmethod
    def _split_by_headers(
        cls, content: str, display_name: str, source_file: str
    ) -> list[ChunkInfo]:
        """Split content by Markdown headers — one chunk per section.

        Each header-delimited section that is at least MIN_CHUNK_SIZE becomes its own
        chunk, so individually meaningful entries (spells, monsters, items) are each
        retrievable on their own. Only tiny fragments below MIN_CHUNK_SIZE are folded
        into a neighbouring section to avoid unusably small orphans, and any single
        oversized section is hard-split to respect MAX_CHUNK_SIZE.

        Headers are split at every level (# through ######) so the finest meaningful
        unit of structure is preserved. Each chunk's ``section_path`` includes its
        PARENT header chain ("Chapter -> Section") so nested sub-sections keep their
        context in the display name used for retrieval and reranking.
        """
        # Step 1: Collect all header regions (each includes its header line + content until next header)
        headers = list(cls.HEADER_RE.finditer(content))
        if not headers:
            return []

        raw_chunks: list[tuple[str, int, str]] = []  # (chunk text, size, section path)

        preamble = content[: headers[0].start()].strip()
        if preamble:
            raw_chunks.append((preamble, len(preamble), "Preamble"))

        # Heading stack for parent inheritance: a chunk under "### Quests" inside
        # "## Notizen und offene Fäden" gets the path "Notizen und offene Fäden -> Quests"
        # so sub-sections keep their parent's context in the display name (and thus in
        # retrieval/rerank identity). Without this, small ### fragments are just an
        # unlabeled bullet list and rank near zero on queries for the parent topic.
        heading_stack: list[tuple[int, str]] = []

        for i, header_match in enumerate(headers):
            header_text = header_match.group(2).strip()
            level = len(header_match.group(1))
            prefix = "#" * level

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, header_text))
            section_path = " -> ".join(t for _, t in heading_stack)

            # Get content from this header to the next (or end of file)
            start = header_match.end()
            end = headers[i + 1].start() if i + 1 < len(headers) else len(content)

            section_content = content[start:end].strip()
            if not section_content or not section_content.replace('#', '').replace('*', '').strip():
                continue

            # Full chunk including the header line itself
            full_chunk_text = f"{prefix} {header_text}\n{section_content}"
            raw_chunks.append((full_chunk_text, len(full_chunk_text), section_path))

        if not raw_chunks:
            return []

        # Step 2: Emit each real section (>= MIN_CHUNK_SIZE) as its OWN chunk so every
        # self-contained entry (a spell, a monster, an item) stays individually retrievable.
        # Tiny fragments (< MIN_CHUNK_SIZE) are folded into the next real section — or the
        # previous one if they trail the document — so we never emit unusably small orphans.
        # A single section that is itself oversized is hard-split so no chunk exceeds
        # MAX_CHUNK_SIZE (the embedder context safety margin).
        merged_texts: list[str] = []
        merged_paths: list[str] = []
        pending_small: str = ""
        pending_path: str = "Preamble"

        for text, size, path in raw_chunks:
            if size >= cls.MIN_CHUNK_SIZE:
                pieces = cls._hard_split(text)
                if pending_small:
                    # Folded fragments take the REAL section's path — they are
                    # subordinate to it, not the other way around.
                    pieces[0] = pending_small + "\n---\n" + pieces[0]
                    pending_small = ""
                merged_texts.extend(pieces)
                merged_paths.extend([path] * len(pieces))
            else:
                if not pending_small:
                    pending_path = path
                pending_small = (pending_small + "\n---\n" + text) if pending_small else text

        # Flush trailing tiny fragments: attach to the last real chunk, or emit alone.
        if pending_small:
            if merged_texts:
                merged_texts[-1] = merged_texts[-1] + "\n---\n" + pending_small
            else:
                merged_texts.append(pending_small)
                merged_paths.append(pending_path)

        if not merged_texts:
            return []

        logger.debug("Header split produced %d chunk(s)", len(merged_texts))

        # Step 3: Convert to ChunkInfo objects (section_path carried from step 1,
        # so nested sections include their parent header chain).
        result: list[ChunkInfo] = []
        for idx, section_text in enumerate(merged_texts):
            path = merged_paths[idx]
            content = section_text.strip()
            if " -> " in path:
                # Nested section: prepend the parent chain to the CONTENT itself.
                # Every scoring path (dense embedding, BM25, cross-encoder rerank)
                # sees `content`, not the display name — without this a tiny
                # "### Quests" fragment stays an unlabeled bullet list that ranks
                # near zero on queries for the parent topic. The breadcrumb also
                # tells the LLM which session/section an attached fragment came from.
                content = f"{path}\n{content}"
            result.append(
                ChunkInfo(
                    display_name=display_name,
                    source_file=source_file,
                    section_path=path,
                    content=content,
                    header_hash=cls._hash(content),
                )
            )
        return result

    @classmethod
    def _hard_split(cls, text: str) -> list[str]:
        """Split *text* into pieces each <= MAX_CHUNK_SIZE (used for oversized sections).

        Splits on lines so structural content (lists/tables) stays intact as far as
        possible; the first piece keeps the section's header line.
        """
        if len(text) <= cls.MAX_CHUNK_SIZE:
            return [text]
        pieces: list[str] = []
        cur = ""
        size = 0
        for line in text.splitlines():
            if not line.strip():
                continue
            if len(line) > cls.MAX_CHUNK_SIZE:
                # Single monster line (no newlines at all) must still respect the
                # cap — slice it at word boundaries (§2.3 enforcement).
                if cur:
                    pieces.append(cur)
                    cur, size = "", 0
                part = ""
                for w in line.split(" "):
                    if part and len(part) + len(w) + 1 > cls.MAX_CHUNK_SIZE:
                        pieces.append(part)
                        part = w
                    else:
                        part = f"{part} {w}" if part else w
                if part.strip():
                    pieces.append(part)
                continue
            add = len(line) + (1 if cur else 0)
            if cur and size + add > cls.MAX_CHUNK_SIZE:
                pieces.append(cur)
                cur, size = line, len(line)
            else:
                cur = f"{cur}\n{line}" if cur else line
                size += add
        if cur:
            pieces.append(cur)
        return [p for p in pieces if p.strip()]

    @classmethod
    def _split_by_paragraphs(
        cls, content: str, display_name: str, source_file: str
    ) -> list[ChunkInfo]:
        """Split content by paragraphs or fixed-size chunks."""
        # Split on double newlines (paragraphs)
        paragraphs = re.split(r"\n\s*\n", content.strip())

        chunks: list[ChunkInfo] = []
        current_chunk: list[str] = []
        current_size = 0

        for para in paragraphs:
            para = para.strip()
            if not para or len(para) < cls.MIN_CHUNK_SIZE:
                continue

            # If adding this paragraph exceeds max chunk size, emit current chunk
            if current_chunk and current_size + len(para) > cls.MAX_CHUNK_SIZE:
                chunks.append(
                    ChunkInfo(
                        display_name=display_name,
                        source_file=source_file,
                        section_path="Paragraph group",
                        content="\n\n".join(current_chunk),
                        header_hash="",
                    )
                )
                current_chunk = []
                current_size = 0

            current_chunk.append(para)
            current_size += len(para)

        # Emit remaining chunk
        if current_chunk:
            chunks.append(
                ChunkInfo(
                    display_name=display_name,
                    source_file=source_file,
                    section_path="Paragraph group",
                    content="\n\n".join(current_chunk),
                    header_hash="",
                )
            )

        return chunks

    @classmethod
    def _split_adaptive(
        cls, content: str, display_name: str, source_file: str
    ) -> list[ChunkInfo]:
        """Adaptive Chunking: choose best strategy based on document structure.

        Uses intrinsic metrics (Block Integrity, Structural Coherence) to decide
        whether header-based or paragraph-based chunking is superior for this specific file.
        """
        line_count = len(content.splitlines())

        # If small enough, keep as single block (preserves semantic coherence).
        # Size-guarded (code review §2.3): a SHORT-but-WIDE headerless doc must
        # not bypass the MAX_CHUNK_SIZE embedder budget.
        if line_count < 50 and len(content) <= cls.FULL_DOC_CHAR_LIMIT:
            logger.debug("File %s: adaptive split to single block (%d lines)", source_file, line_count)
            return [
                ChunkInfo(
                    display_name=display_name,
                    source_file=source_file,
                    section_path="Full Document",
                    content=content.strip(),
                    header_hash="",
                )
            ]

        # Check for list/table markers that might be broken by paragraph splitting
        list_markers = sum(1 for line in content.splitlines() if line.strip().startswith(('-', '*', '•', '>', '|')))
        paragraph_count = len(re.split(r"\n\s*\n", content.strip()))

        # If there are many structural markers but few paragraphs, paragraph splitting
        # would break Block Integrity. Use recursive size-based chunking instead.
        if list_markers > paragraph_count and line_count > 100:
            logger.debug("File %s: adaptive split by structure (dense content, %d lines)", source_file, line_count)
            return cls._split_recursive_by_size(content, display_name, source_file)

        # Default: use standard paragraph splitting for structure-awareness
        return cls._split_by_paragraphs(content, display_name, source_file)

    @classmethod
    def _split_recursive_by_size(
        cls, content: str, display_name: str, source_file: str
    ) -> list[ChunkInfo]:
        """Recursive size-based splitting for dense/unstructured content.

        Splits by individual lines while respecting MAX_CHUNK_SIZE to preserve
        structural integrity (lists, tables) better than paragraph splitting.
        """
        chunks: list[ChunkInfo] = []
        current_lines: list[str] = []
        current_size = 0

        for line in content.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            if current_size + len(stripped) > cls.MAX_CHUNK_SIZE and current_lines:
                chunks.append(
                    ChunkInfo(
                        display_name=display_name,
                        source_file=source_file,
                        section_path="Structured chunk",
                        content="\n".join(current_lines),
                        header_hash="",
                    )
                )
                current_lines = []
                current_size = 0

            current_lines.append(stripped)
            current_size += len(stripped)

        if current_lines:
            chunks.append(
                ChunkInfo(
                    display_name=display_name,
                    source_file=source_file,
                    section_path="Structured chunk",
                    content="\n".join(current_lines),
                    header_hash="",
                )
            )

        return chunks

    @staticmethod
    def _hash(text: str) -> str:
        """Stable short hash for header deduplication.

        Uses blake2b, NOT the built-in ``hash()``: PYTHONHASHSEED randomization
        made the old value differ between processes, so any comparison of this
        field across runs (now or in the future) was silently meaningless.
        """
        return hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()


def _normalize_display_name(p: pathlib.Path, base_name: str) -> str:
    """Build human-readable display name from path and filename."""
    stem = p.stem
    clean_stem = re.sub(r"^\d+", "", stem)
    return f"{clean_stem}{p.suffix}" if clean_stem else base_name

