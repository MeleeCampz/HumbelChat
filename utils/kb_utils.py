import pathlib
import logging

log = logging.getLogger("bot")

def log_top_kb_files(kb_path: pathlib.Path, top_n: int = 5) -> None:
    """Logs the largest files in the KB directory."""
    if not kb_path.exists():
        return

    files = []
    for p in kb_path.rglob("*"):
        # Skip hidden files AND anything inside hidden dirs (e.g.
        # .vector_index_cache/vector_index.db) — internal state, not docs.
        if any(part.startswith(".") for part in p.relative_to(kb_path).parts):
            continue
        # `is_file()` is a stat too: a file deleted between rglob() and here raises
        # OSError from the FILTER, which is how one vanished file aborted the whole
        # ranking on the host (2026-12-05). Both reads belong inside the guard.
        if not p.name.endswith(".chunks.jsonl"):
            try:
                if p.is_file():
                    files.append((p.name, p.stat().st_size))
            except OSError:
                continue

    # Sort by size descending
    files.sort(key=lambda x: x[1], reverse=True)

    if not files:
        log.info("No KB files found to rank.")
        return

    log.info("--- Top %d Knowledge Base Files (by size) ---", top_n)
    for i, (name, size) in enumerate(files[:top_n]):
        log.info("%d. %s (%s MB)", i + 1, name, f"{size / (1024*1024):.2f}")
    log.info("---------------------------------------------")
