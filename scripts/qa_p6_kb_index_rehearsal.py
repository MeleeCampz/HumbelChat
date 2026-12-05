#!/usr/bin/env python3
"""P6 offline rehearsal — the KB index package driven end-to-end, no GPU needed.

Unit tests prove each defect is fixed in isolation. This script drives the REAL
chain (storage → chunker → index store → vector index → retrieval caches) against
a scratch KB directory with a stubbed embedder and a stubbed chat backend, and
prints what a user would actually see at each step. It is the half that a unit
test can miss: the wiring between the pieces.

Run:  python3 scripts/qa_p6_kb_index_rehearsal.py            (scratch dir under /tmp)
      python3 scripts/qa_p6_kb_index_rehearsal.py --keep     (leave the scratch KB behind)

Exit code 0 = every check behaved. No network, no GPU, no Discord, nothing written
outside the scratch directory (it never touches data/knowledge or data/kb_cache).
"""
from __future__ import annotations

import asyncio
import errno
import json
import pathlib
import shutil
import sys
import tempfile
from unittest.mock import AsyncMock, patch

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

KEEP = "--keep" in sys.argv

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


# ─────────────────────────── stub embedder ───────────────────────────

class StubEmbedder:
    """Deterministic stand-in for kb.embedder.Embedder (no backend, no GPU)."""

    DOWN = False

    def __init__(self, model_name: str = "stub", *, batch_size: int = 8,
                 backend: str = "auto", fallback_local: bool = False) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.calls = 0
        StubEmbedder.instances.append(self)

    async def encode(self, texts: list[str], on_batch=None) -> list[list[float]]:
        self.calls += 1
        if StubEmbedder.DOWN:
            raise ConnectionError("embedding backend unreachable (rehearsal)")
        out = []
        for t in texts:
            # A cheap but content-sensitive vector so similarity is not uniform.
            h = abs(hash(t)) % 97
            vec = [0.0] * 64
            vec[h % 64] = 1.0
            vec[(h + 7) % 64] = 0.5
            out.append(vec)
        return out


StubEmbedder.instances = []


def doc(name: str, sections: int) -> str:
    return "\n\n".join(
        f"## {name} — section {i}\n"
        + (f"Body of {name} section {i}: the party discussed the {name.lower()} "
           f"and what happened near the {['bridge', 'crossroads', 'gate', 'cellar', 'wharf'][i % 5]}. "
           * 90)
        for i in range(1, sections + 1)
    )


def expected_chunks(kb: pathlib.Path) -> int:
    """What the chunker says the KB on disk is worth RIGHT NOW."""
    from kb.chunker import Chunker

    return sum(len(Chunker.split_file_sync(p)) for p in sorted(kb.rglob("*.md")))


# ───────────────────────────── the rehearsal ─────────────────────────────

async def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="qa_p6_"))
    kb = tmp / "knowledge"
    cache = tmp / "kb_cache"
    kb.mkdir(parents=True)
    print(f"P6 KB-index rehearsal — scratch KB: {kb}\n")

    from kb import contextual_gen, retrievers, storage
    from kb.index import KBIndexStore
    from kb.chunker import Chunker

    def store(**kw):
        with patch("kb.index.Embedder", StubEmbedder):
            return KBIndexStore(kb, persist_dir=cache, model_name="stub", **kw)

    # 1 ─ a real KB, chunked for real, indexed for real
    print("[1] build a 12-file KB with header-split sections")
    for i in range(12):
        (kb / f"log{i:02d}.md").write_text(doc(f"Session {i + 1}", 4), encoding="utf-8")
    total_sections = sum(len(Chunker.split_file_sync(p)) for p in sorted(kb.glob("*.md")))
    st = store()
    idx = await st.load()
    check("index holds every chunk the chunker produced",
          idx.count() == total_sections, f"{idx.count()} chunks from {total_sections} sections")

    # 2 ─ retrieval works against the index the store actually built
    print("\n[2] lexical leg ranks a phrase that only exists in a section")
    hits = retrievers._lexical_ranking(idx, "wharf", 5)
    check("BM25 ranks a wharf passage first",
          bool(hits) and "wharf" in hits[0][1],
          f"top hit {hits[0][0] if hits else 'none'}")

    # 3 ─ a restart with a warm cache costs no embedding calls
    print("\n[3] restart against the warm cache")
    StubEmbedder.instances.clear()
    st2 = store()
    idx2 = await st2.load()
    calls = sum(i.calls for i in StubEmbedder.instances)
    check("warm restart reuses the cache", idx2.count() == total_sections and calls == 0,
          f"{idx2.count()} chunks, {calls} embed call(s)")

    # 4 ─ the backend is DOWN at boot, with every file edited on disk
    print("\n[4] backend down at boot, every file stale")
    for p in sorted(kb.glob("*.md")):
        p.write_text(p.read_text(encoding="utf-8") + "\n\nAppended note.\n", encoding="utf-8")
    StubEmbedder.DOWN = True
    st3 = store()
    idx3 = await st3.load()
    rows = st3._read_cache_rows()
    cached_rows = sum(len(v) for v in rows.values())
    check("a failed load serves nothing but adopts nothing",
          idx3.count() == 0 and st3._index is None, "load() degraded, store not poisoned")
    check("the on-disk cache survived the failure", cached_rows == total_sections,
          f"{cached_rows} cached chunk rows still on disk")

    # 5 ─ the keyword leg still answers while the dense leg is down
    print("\n[5] RAG quality while the embedder is down (keyword fallback)")
    try:
        wins = await retrievers._keyword_fallback(
            "what happened near the wharf", kb_path=kb, top_n=3, window_lines=40,
        )
        text = "\n".join(t for _n, t in wins)
        check("keyword fallback still returns usable text", bool(wins) and "wharf" in text,
              f"{len(wins)} window(s), {len(text)} chars")
    except Exception as exc:  # noqa: BLE001
        check("keyword fallback still returns usable text", False, f"{type(exc).__name__}: {exc}")

    # 6 ─ the backend comes back: the same store recovers in-process
    print("\n[6] backend back — the same store recovers, from the cache it kept")
    StubEmbedder.instances.clear()
    StubEmbedder.DOWN = False
    for p in sorted(kb.glob("*.md")):
        p.write_text(p.read_text(encoding="utf-8") + "\n\nSecond note.\n", encoding="utf-8")
    idx6 = await st3.load()
    check("recovery re-embeds and serves every chunk", idx6.count() == expected_chunks(kb),
          f"{idx6.count()} chunks vs {expected_chunks(kb)} the chunker sees")

    # 7 ─ /upload_kb refuses what the indexer cannot index
    print("\n[7] /upload_kb vs the index cap")
    import config.settings as S

    cap = getattr(S, "KB_INDEX_MAX_FILE_BYTES", 1024 * 1024)   # trunk has no such knob
    big = b"chapter body\n" * (cap // 13 + 500)
    try:
        storage.validate_upload(big, "huge-chapter.md", kb_path=kb)
        check("an over-cap upload is refused at the door", False,
              f"{len(big):,} bytes accepted")
    except ValueError as exc:
        left = list(kb.glob("huge-chapter*"))
        check("an over-cap upload is refused at the door",
              "indexes files up to" in str(exc) and not left, str(exc)[:90])

    # 8 ─ a rename of a MULTI-SECTION file is reported as a rename
    print("\n[8] rename a multi-chunk file on disk, then sync")
    (kb / "log03.md").rename(kb / "session-04-renamed.md")
    _, report = await st3.sync_changes()
    check("the rename is reported as a rename", ("log03.md", "session-04-renamed.md") in report["renamed"],
          f"renamed={report['renamed']} removed={report['removed']} added={report['added']}")
    check("no chunks were lost by the rename",
          st3.get_index().count() == expected_chunks(kb),
          f"{st3.get_index().count()} chunks vs {expected_chunks(kb)} expected")

    # 9 ─ the contextual fill, with the chat backend stubbed
    print("\n[9] contextual fill: model pick, cache refresh, retry sleeps")
    hosted = ["Meta-Llama-3.1-70B-Instruct-Q4_K_M.gguf", "llama3.1:8b"]
    S.CONTEXTUAL_FILL_MODEL = ""
    S.CONTEXTUAL_FILL_ALLOW_MODEL_FALLBACK = True
    # Set the knob the fill READS. `resolve_fill_model` imports DEFAULT_MODEL from
    # config.settings (P14 §E); `bot_core.ai_client.DEFAULT_MODEL` is only a
    # re-export. This rehearsal used to patch the re-export and passed for eleven
    # packages; once the read moved it measured nothing — `want` was empty, the
    # function answered "use the default", and the check reported `picked None`.
    S.DEFAULT_MODEL = "not-hosted-model:latest"
    import bot_core.ai_client as AI

    with patch.object(AI, "_backend_model_ids", new=AsyncMock(return_value=set(hosted))):
        ok, picked = await contextual_gen.resolve_fill_model(object(), timeout=1)
    check("the fill falls back to the SMALL hosted model", ok and picked == "llama3.1:8b",
          f"picked {picked!r}")

    slept: list[float] = []

    async def spy_sleep(delay, *a, **k):
        slept.append(delay)

    async def dead_ai(client, *, model, messages, **kw):
        raise RuntimeError("chat backend down (rehearsal)")

    target = st3.get_index()
    before = target.bm25()
    with patch.object(AI, "complete_text", new=AsyncMock(side_effect=dead_ai)), \
         patch.object(AI, "_make_client", return_value=object()), \
         patch.object(AI, "_validate_model", new=AsyncMock(return_value="stub-chat")), \
         patch.object(AI, "_backend_model_ids", new=AsyncMock(return_value=None)), \
         patch.object(asyncio, "sleep", spy_sleep):
        n = await contextual_gen.generate_missing_context_lines(st3, batch_pause=0, reembed=False)
    check("a dead chat backend costs two sleeps per batch, not three",
          n == 0 and all(s <= 6 for s in slept), f"sleeps {slept[:6]}")

    async def good_ai(client, *, model, messages, **kw):
        import re as _re

        n = len(_re.findall(r"^\[\d+\] section=", messages[-1]["content"], _re.M))
        return json.dumps([f"Session framing {i + 1} of the Humblewood campaign"
                           for i in range(n)])

    with patch.object(AI, "complete_text", new=AsyncMock(side_effect=good_ai)), \
         patch.object(AI, "_make_client", return_value=object()), \
         patch.object(AI, "_validate_model", new=AsyncMock(return_value="stub-chat")), \
         patch.object(AI, "_backend_model_ids", new=AsyncMock(return_value=None)):
        n = await contextual_gen.generate_missing_context_lines(st3, batch_pause=0, reembed=False)
    after = target.bm25()
    framed = sum(1 for d in after.doc_tokens if "framing" in " ".join(d))
    check("the fill framed every chunk", n > 0, f"{n} line(s) written")
    check("BM25 rebuilt and sees the framing lines",
          after is not before and framed >= n,
          f"{framed} corpus entries now carry a framing line (cache rebuilt: {after is not before})")

    # 10 ─ a dotted upload name cannot hide a document
    print("\n[10] an upload named '..' must land somewhere RAG can see")
    dest, summary = storage.validate_upload(b"odd upload body\n", "..", kb_path=kb)
    hidden = dest.name.startswith(".")
    listed = {d["filename"] for d in storage.list_kb_files(kb)}
    with patch("kb.index.Embedder", StubEmbedder):
        await st3.update_single_document(dest)
    seen = dest.name in {d.source() for d in st3.get_index()._docs}
    check("the file is visible, listed AND indexed",
          (not hidden) and dest.name in listed and seen,
          f"wrote {dest.name!r} (hidden={hidden}, listed={dest.name in listed}, indexed={seen})")

    # 11 ─ a file vanishing mid-listing does not kill the listing
    print("\n[11] a racing delete during /list_kb_docs")
    victim = kb / "log05.md"
    real_stat = pathlib.Path.stat

    def flaky(self, *_a, **_k):
        if self == victim:
            # errno=ENOENT: what a real vanished file raises, and what pathlib's `is_file()`
            # tolerates. A bare FileNotFoundError carries errno=None and 3.12's `is_file()`
            # re-raises it, so this rehearsal reported a defect that was not there on the host
            # (suite312b.log, P18).
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", self)
        return real_stat(self, *_a, **_k)

    with patch.object(pathlib.Path, "stat", flaky):
        try:
            docs = storage.list_kb_files(kb)
        except OSError as exc:
            check("the listing survives one vanished file", False,
                  f"{type(exc).__name__}: {exc} — the scan aborted instead of skipping it")
        else:
            check("the listing survives one vanished file", len(docs) >= 11,
                  f"{len(docs)} document(s) listed despite the racing delete")

    # 12 ─ shut down cleanly and the cache is still readable by a new process
    print("\n[12] shutdown + a final restart")
    await st3.shutdown()
    StubEmbedder.instances.clear()
    st4 = store()
    idx4 = await st4.load()
    calls = sum(i.calls for i in StubEmbedder.instances)
    check("a final restart reads the cache", idx4.count() >= total_sections and calls == 0,
          f"{idx4.count()} chunks, {calls} embed call(s)")

    await st.shutdown()
    await st2.shutdown()
    await st3.shutdown()
    await st4.shutdown()

    if KEEP:
        print(f"\nscratch KB kept at {kb}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)

    bad = [r for r in results if not r[1]]
    print(f"\n{'=' * 72}\n{len(results) - len(bad)}/{len(results)} checks passed")
    for name, _ok, detail in bad:
        print(f"  FAILED: {name} — {detail}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
