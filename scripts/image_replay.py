#!/usr/bin/env python3
"""Re-render recorded image requests through the CURRENT composer and diff them.

The A/B harness of the pipeline-v2 rewrite (review §6, step 3). It reads a records JSONL —
either `bot_core/image_records` output (two stage lines per request) or the step-1 baseline
file — rebuilds each request's PLAN, re-composes it with today's composer, and prints what
changed. No model calls, no Discord, no GPU: a prompt-shape change is inspected here first,
then painted (`--paint`) with repeated arms before anyone calls it better (AGENTS: the
renderer is stochastic, single renders decide nothing).

Usage (host, repo `.venv` — rendering only):

    .\\.venv\\Scripts\\python.exe scripts\\image_replay.py data\\image_probes\\2026-12-05_v2_baseline\\records.jsonl
    .\\.venv\\Scripts\\python.exe scripts\\image_replay.py data\\image_records\\2026-12-05.jsonl --json
    .\\.venv\\Scripts\\python.exe scripts\\image_replay.py <records.jsonl> --diff

Painting (inside the bot container, where Studio and the .env live):

    docker compose exec -T bot python scripts/image_replay.py /app/data/image_records/2026-12-05.jsonl --paint

Each row reports: chars old/new, figure count, the smallest figure block (`min block`, the
§22.1 number), finding counts by code, cuts, and the two structural invariants (style sentence
first, count line present). `--diff` prints the old and the new prompt head for the rows that
changed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from collections import Counter
from typing import Any, Sequence

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bot_core import image_prompt, images, prompt_profile  # noqa: E402


# ── reading records (product shape + the step-1 baseline shape) ─────────────────

def load_records(path: pathlib.Path) -> list[dict[str, Any]]:
    """One dict per request: {id, request, plan, old_prompt, old_findings, old_blocks}.

    Product records are two lines per request (stages "rewrite" and "paint"); the paint line
    repeats the shared fields, so the LAST line for an id is the complete one. The baseline
    file (2026-12-05 step 1) kept the plan and the composer result inside `composes[]` — the
    last entry there is the prompt that was painted.
    """
    rows: list[dict[str, Any]] = []
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "composes" in raw:                      # baseline shape
            comps = raw.get("composes") or []
            last = comps[-1] if comps else {}
            result = last.get("result") or {}
            rows.append({
                "id": raw.get("id") or raw.get("request_id") or raw.get("request", "")[:20],
                "request": raw.get("request", ""),
                "plan": last.get("plan"),
                "old_prompt": raw.get("prompt") or result.get("prompt") or "",
                "old_findings": result.get("findings") or [],
                "old_blocks": result.get("block_chars") or [],
                "old_figures": result.get("figures"),
            })
            continue
        rid = str(raw.get("request_id") or "")
        if not rid:
            continue
        if rid not in merged:
            order.append(rid)
        row = merged.setdefault(rid, {})
        row.update(raw)                            # later stage wins the shared fields
    for rid in order:
        raw = merged[rid]
        rows.append({
            "id": rid,
            "request": raw.get("request", ""),
            "plan": raw.get("refined_plan") or raw.get("plan"),
            "old_prompt": raw.get("prompt") or "",
            "old_findings": raw.get("findings") or [],
            "old_blocks": raw.get("block_chars") or [],
            "old_figures": raw.get("figures"),
        })
    return rows


# ── re-rendering ───────────────────────────────────────────────────────────────

def render(record: dict[str, Any], anchors: dict[str, Any],
           profile: prompt_profile.Profile) -> image_prompt.Composed | None:
    """Rebuild the recorded PLAN and compose it with the current composer (no model)."""
    plan = image_prompt._plan_from_json(record["plan"] or {}) \
        if isinstance(record.get("plan"), dict) else None
    if plan is None:
        return None
    return images.compose_from_plan(plan, anchors, profile,
                                    request_text=record.get("request", ""))


def _invariants(prompt: str, style: str) -> dict[str, bool]:
    return {
        "style_first": image_prompt._norm(prompt).startswith(image_prompt._norm(style)),
        "count_line": "named figure" in prompt,
    }


def compare(record: dict[str, Any], new: image_prompt.Composed | None,
            style: str) -> dict[str, Any]:
    old = record.get("old_prompt") or ""
    row: dict[str, Any] = {
        "id": record["id"],
        "request": (record.get("request") or "")[:40],
        "old_chars": len(old),
        "rendered": new is not None,
    }
    if new is None:
        row.update(new_chars=None, delta=None, error="record has no usable plan")
        return row
    old_blocks = [int(n) for n in record.get("old_blocks") or [] if isinstance(n, (int, float))]
    row.update(
        new_chars=len(new.prompt),
        delta=len(new.prompt) - len(old),
        old_figures=record.get("old_figures"),
        new_figures=new.figures,
        old_min_block=min(old_blocks) if old_blocks else None,
        new_min_block=min(new.block_chars) if new.block_chars else 0,
        old_findings=dict(Counter(f.get("code", "?") for f in record.get("old_findings") or [])),
        new_findings=dict(Counter(f.code for f in new.findings)),
        old_cuts=len(record.get("old_findings") or []) and None,
        new_cuts=len(new.cuts),
        changed=bool(old) and image_prompt._norm(old) != image_prompt._norm(new.prompt),
        **_invariants(new.prompt, style),
    )
    row.pop("old_cuts", None)          # the old cut count is not recorded per request
    return row


def _print_table(rows: Sequence[dict[str, Any]], *, show_diff: bool) -> None:
    print(f"  {'request':40} {'old':>6} {'new':>6} {'delta':>6} {'fig':>7} {'minblk':>7}  changes")
    for r in rows:
        if not r.get("rendered"):
            print(f"  {r['request']:40} {r['old_chars']:>6} {'—':>6} {'—':>6} {'—':>7} "
                  f"{'—':>7}  {r.get('error', '')}")
            continue
        changes = []
        if r["new_chars"] != r["old_chars"]:
            changes.append("chars")
        if r.get("old_figures") not in (None, r["new_figures"]):
            changes.append("figures")
        if r.get("old_min_block") not in (None, r["new_min_block"]):
            changes.append("min-block")
        if r["old_findings"] != r["new_findings"]:
            changes.append("findings")
        if not r["style_first"] or not r["count_line"]:
            changes.append("INVARIANT")
        print(f"  {r['request']:40} {r['old_chars']:>6} {r['new_chars']:>6} "
              f"{r['delta']:>+6} {str(r.get('new_figures')):>7} "
              f"{(str(r.get('new_min_block')) if r.get('new_figures') else '-'):>7}  {', '.join(changes) or 'same'}")
        if show_diff and r.get("changed"):
            old = r.pop("_old_prompt")
            new = r.pop("_new_prompt")
            print(f"    old: {old[:220]}")
            print(f"    new: {new[:220]}")


# ── painting (container only) ─────────────────────────────────────────────────

async def paint(prompts: Sequence[str], *, size: int,
                out: pathlib.Path, seeds: Sequence[int | None] | None = None) -> list[str]:
    """Paint the re-rendered prompts in ONE image-mode window (container only).

    `seeds` pins the sampler per prompt. On this stack (8 steps, CFG 1.0) the seed is the
    only variable left inside the renderer, so a replay painted with the seed the ORIGINAL
    used is a paired comparison — the prompt is then the only thing that changed.
    """
    if not prompts:
        return []
    out.mkdir(parents=True, exist_ok=True)
    results = await images.generate_images(list(prompts), size=size,
                                           seeds=list(seeds) if seeds else None)
    saved: list[str] = []
    for i, png in enumerate(results, 1):
        if isinstance(png, Exception) or png is None:
            print(f"  paint {i} FAILED: {png!r}", file=sys.stderr)
            continue
        path = out / f"replay-{i:02d}.png"
        path.write_bytes(png)
        saved.append(str(path))
        print(f"  painted {path}")
    return saved


def main(argv: Sequence[str] | None = None) -> int:
    # The host console is cp1252 (the gate learned this the hard way): a request text with a
    # curly quote must not kill the table after the work is done.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):  # pragma: no cover - replaced stream in tests
            pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("records", help="records JSONL (image_records output or the step-1 baseline)")
    ap.add_argument("--json", action="store_true", help="one REPLAY_JSON=… line for a machine reader")
    ap.add_argument("--diff", action="store_true", help="print the old/new prompt head for changed rows")
    ap.add_argument("--paint", action="store_true",
                    help="paint the re-rendered prompts (needs the bot container: Studio + .env)")
    ap.add_argument("--size", type=int, default=1024, help="paint size (default 1024)")
    ap.add_argument("--seed", type=int, default=None,
                    help="pin the sampler for every replayed prompt (paired comparison); "
                         "a record's own paint.seed is used when this is omitted and the "
                         "record has one")
    ap.add_argument("--out", default="", help="paint output dir (default data/image_probes/replay-<ts>)")
    args = ap.parse_args(argv)

    path = pathlib.Path(args.records)
    if not path.is_file():
        print(f"ERROR: {path} does not exist", file=sys.stderr)
        return 2
    records = load_records(path)
    if not records:
        print(f"ERROR: no records in {path}", file=sys.stderr)
        return 2

    anchors = images._load_anchors()
    profile = prompt_profile.load()
    if not profile.style:
        print("WARNING: the campaign profile has no style sentence — the composer holds no "
              "campaign wording, so prompts will not open with one", file=sys.stderr)

    rows: list[dict[str, Any]] = []
    prompts: list[str] = []
    for rec in records:
        composed = render(rec, anchors, profile)
        row = compare(rec, composed, profile.style)
        if composed is not None:
            row["_old_prompt"] = rec.get("old_prompt") or ""
            row["_new_prompt"] = composed.prompt
            prompts.append(composed.prompt)
        rows.append(row)

    if args.json:
        print("REPLAY_JSON=" + json.dumps(
            {"records": len(rows), "rendered": len(prompts),
             "changed": sum(1 for r in rows if r.get("changed")),
             "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]},
            ensure_ascii=False))
    else:
        print(f"image replay — {len(rows)} record(s) from {path.name}, "
              f"composer {profile.source}")
        print(f"  anchors: {len(anchors)} | style {len(profile.style)} chars | "
              f"budget base={profile.base_chars} per_figure={profile.chars_per_figure} "
              f"max={profile.max_chars}")
        print(f"  changed: {sum(1 for r in rows if r.get('changed'))} / {len(rows)}")
        _print_table(rows, show_diff=args.diff)

    if args.paint:
        import asyncio
        out = pathlib.Path(args.out) if args.out else (
            _REPO_ROOT / "data" / "image_probes" / f"replay-{time.strftime('%Y%m%dT%H%M%S')}")
        print(f"painting {len(prompts)} prompt(s) into {out}")
        # A record's own seed makes the replay a PAIR: same sampler, new prompt.
        seeds: list[int | None] = []
        for rec in records:
            if not (rec.get("old_prompt") or ""):
                continue
            paint_line = rec.get("paint") or {}
            seeds.append(args.seed if args.seed is not None
                         else paint_line.get("seed"))
        saved = asyncio.run(paint(prompts, size=args.size, out=out, seeds=seeds))
        print(f"  {len(saved)} frame(s) written")

    return 0 if all(r.get("rendered") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
