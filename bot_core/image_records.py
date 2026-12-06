"""One record per image request (pipeline v2, step 2 of the rewrite).

Why this module exists
---------------------
Until now the only trace of a request was a handful of log lines. Every architecture
decision in `docs/internal/IMAGE_PROMPT_PIPELINE_ANALYSIS_2026-11.md` had to be
reconstructed from a live run afterwards, and the 2026-12 review could only measure a
21-rewrite window because nothing kept the plan, the evidence, the findings and the
prompt together. This module keeps them, per request, as one JSON line.

Two lines per request — three when something was delivered
---------------------------------------------------------
A rewrite and a paint are separated by a mode switch on another card, so they are
recorded as two stages with the SAME ``request_id``:

    {"stage": "rewrite", "request_id": "...", plan, evidence, findings, cuts, prompt …}
    {"stage": "paint",   "request_id": "...", paint: {seconds, bytes, size, file, seed}}
    {"stage": "deliver", "request_id": "...", paint: {delivered: [{format, bytes} …]}}

The DELIVER line exists because "what the renderer produced" and "what the channel
got" are different sizes once delivery encodes (webp, backlog #88): `paint.bytes` is
the Studio PNG, `delivered` is the upload. Two numbers, one place to compare them.

A reader groups by ``request_id`` and takes the last line. That ordering keeps a
record complete even when the paint never happens (the rewrite line is already on
disk), which is exactly the failure the review called out: "no per-request artifact".

What a record is for
--------------------
* `scripts/image_replay.py` re-renders the recorded PLAN through the current composer
  and diffs old vs new prompt — the A/B harness the rewrite's later steps are
  measured with.
* A finding is actionable only if you can see the plan that produced it; the record
  is the plan.
* Nothing here may fail a generation: every write is best-effort and logs once.

Settings: ``IMAGE_RECORD_ENABLED`` (default true), ``IMAGE_RECORD_DIR`` (default
``<KB_PATH>/../image_records``, i.e. `data/image_records`, inside the bind mount).
"""
from __future__ import annotations

import json
import logging
import pathlib
import threading
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from collections.abc import Iterable
from typing import Any, cast

from config import settings

log = logging.getLogger("bot.image_records")

_LOCK = threading.Lock()
_write_failures = 0


def _jsonable(obj: Any) -> Any:
    """dataclasses / tuples / nested dicts -> plain JSON types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


@dataclass
class ImageRecord:
    """Everything one request knew and produced. Fields are filled in stages."""

    request: str
    request_id: str
    stage: str = "rewrite"
    source: str = "rewrite"            # "slash" | "session" | "probe"
    channel: tuple[int, int] | None = None
    model: str = ""
    created_at: str = ""
    # ── what the model decided ────────────────────────────────────────────
    plan: dict[str, Any] | None = None          # the first plan
    refined_plan: dict[str, Any] | None = None  # what the refinement turn answered
    refined: bool = False
    turns: list[dict[str, Any]] = field(default_factory=list)  # reply + tool calls per turn
    evidence: list[dict[str, Any]] = field(default_factory=list)  # structured from step 5
    gathered_context: str = ""                  # raw tool transcript (capped), until step 5
    # ── what the renderer produced ────────────────────────────────────────
    prompt: str = ""
    #: Every frame's prompt when a big cast was split (1/2, 2/2); `prompt` is the first.
    frames: list[str] = field(default_factory=list)
    figures: int = 0
    foreground: int = 0
    block_chars: tuple[int, ...] = ()
    findings: list[dict[str, Any]] = field(default_factory=list)
    cuts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)
    invented: list[str] = field(default_factory=list)
    # ── cost / outcome ────────────────────────────────────────────────────
    timings: dict[str, float] = field(default_factory=dict)
    paint: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_json(self) -> dict[str, Any]:
        return cast(dict[str, Any], _jsonable(self))


def begin(*, request: str, source: str = "rewrite",
          channel: "tuple[int, int] | None" = None, model: str = "") -> ImageRecord:
    """A fresh record. The id keeps rewrite and paint lines together."""
    return ImageRecord(
        request=(request or "").strip(),
        request_id=uuid.uuid4().hex[:12],
        source=source,
        channel=(int(channel[0]), int(channel[1])) if channel and len(channel) >= 2 else None,
        model=model,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def record_dir() -> pathlib.Path:
    """Where records go: `IMAGE_RECORD_DIR`, else `<KB_PATH>/../image_records`."""
    raw = (getattr(settings, "IMAGE_RECORD_DIR", "") or "").strip()
    if raw:
        return pathlib.Path(raw)
    return pathlib.Path(settings.KB_PATH).parent / "image_records"


def write(record: ImageRecord) -> pathlib.Path | None:
    """Append one JSON line. Never raises — a record must not fail a generation."""
    global _write_failures
    if not getattr(settings, "IMAGE_RECORD_ENABLED", True):
        return None
    try:
        directory = record_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{datetime.now().strftime('%Y-%m-%d')}.jsonl"
        line = json.dumps(record.as_json(), ensure_ascii=False)
        with _LOCK, path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return path
    except Exception as exc:  # noqa: BLE001 — instrumentation must never fail the work
        _write_failures += 1
        # Once, not per request: a broken mount would otherwise fill the log.
        if _write_failures == 1:
            log.warning("image record could not be written (%s) — continuing without "
                        "records; check IMAGE_RECORD_DIR", exc)
        else:
            log.debug("image record write failed again: %s", exc)
        return None


def read(path: pathlib.Path) -> list[dict[str, Any]]:
    """Records from one JSONL file, in file order (a replay/probe helper)."""
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def by_request(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group stage lines by request id; the LAST line for an id wins the shared fields."""
    grouped: dict[str, dict[str, Any]] = {}
    for rec in records:
        rid = str(rec.get("request_id") or "")
        if not rid:
            continue
        merged = grouped.setdefault(rid, {})
        merged.update(rec)
    return grouped
