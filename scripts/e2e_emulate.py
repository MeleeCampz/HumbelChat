#!/usr/bin/env python3
"""E2E emulation harness — run INSIDE the running bot container.

Invokes a REAL registered slash command (the exact callback wired up in
``main.py``) with a mock interaction, so the full production pipeline
(command dispatch → RAG/embeddings → rerank → LLM → reply formatting) runs
against live config, KB and backends — without any Discord traffic.

Usage (from the repo root on the host):

    docker compose exec -T bot python scripts/e2e_emulate.py /ai message="ping"
    docker compose exec -T bot python scripts/e2e_emulate.py /item_stats
    docker compose exec -T bot python scripts/e2e_emulate.py /character action=list

    # the WHOLE surface, one command (scenario table in scripts/e2e_scenarios.py):
    docker compose exec -T bot python scripts/e2e_emulate.py --all
    docker compose exec -T bot python scripts/e2e_emulate.py --all --tiers safe,chat,image
    docker compose exec -T bot python scripts/e2e_emulate.py --all --json   # + SURFACE_JSON=… line

Options are passed as ``key=value`` pairs matching the command's parameter
names. Supported value types: str, int, float, bool, and Choice[str]
(pass a plain string; use the literal ``None`` for optional params).

Environment:
    E2E_GUILD_ID     fake guild id used in the mock interaction (default 999000001)
    E2E_CHANNEL_ID   fake channel id (default 999000001) — history entries are
                     stored under this key, i.e. test artifacts; clear with /clear_history
    E2E_TIMEOUT      seconds before the run is aborted (default 300)

Exit code: single command — 0 = completed and produced at least one output,
1 = no output captured, 2 = error/timeout. `--all` — 0 = every scenario passed,
1 = at least one FAIL, 2 = bad tier name. Tiers: safe/chat/image run by default
(`--all`), mutating/heavy/paint only when named — see scripts/e2e_scenarios.py.

NOTE: commands whose delivery path goes through ``bot_core.channel_delivery``
REST fallbacks (e.g. /remind posting later) need a logged-in bot and will fail
loudly here — this harness is for turn-based slash commands.

WARNING: outside the container, if you override EMBED_BACKEND=local while the
stored vector index was built with a different model, the mismatch guard may
attempt to REBUILD the live index DB. Back up
data/knowledge/.vector_index_cache/vector_index.db first (see docs/e2e-testing.md).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import inspect
import json as _json
import logging
import os
import pathlib
import sys
import time
import types as _types
import typing
from typing import Any, Union, get_args, get_origin

# Make the repo root importable regardless of cwd (script lives in scripts/).
_REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Importing main builds the bot object and registers every tree command.
# It does NOT connect to Discord (bot.run() only happens under __main__).
import main  # noqa: E402

log = logging.getLogger("bot.e2e_emulate")


class _User:
    def __init__(self) -> None:
        self.id = 999000001
        self.display_name = "e2e-harness"
        self.name = "e2e_harness"

    def __str__(self) -> str:  # handlers log interaction.user directly
        return f"e2e-harness#{self.id}"

    __repr__ = __str__


#: 1x1 transparent PNG — enough for /ocr to download "an image" and reach the
#: vision call; the point is the path, not the pixels.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
_TEXT_FILE = b"e2e surface test document\n\nA tiny text file uploaded by the automated runner.\n"


class _FakeAttachment:
    """The attributes command handlers read off a `discord.Attachment`:
    `filename`, `size`, `content_type`, `url`, and an awaitable `read()`."""

    def __init__(self, filename: str, data: bytes) -> None:
        self.filename = filename
        self.size = len(data)
        self.content_type = "image/png" if filename.endswith(".png") else "text/plain"
        self.url = f"https://cdn.discordapp.com/attachments/0/0/{filename}"
        self._data = data

    async def read(self) -> bytes:
        return self._data

    def __repr__(self) -> str:
        return f"<attachment {self.filename} {self.size}B>"


def attachment_for(kind: str) -> _FakeAttachment:
    if kind == "text":
        return _FakeAttachment("e2e-surface.txt", _TEXT_FILE)
    return _FakeAttachment("e2e-surface.png", _PNG_1X1)


def _make_entry(kind: str, content: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Normalize a send() call into a recordable entry (embed= and embeds=)."""
    entry: dict[str, Any] = {
        "kind": kind,
        # handlers often pass content=None with an embed — keep it falsy
        "content": "" if content is None else str(content),
        "ephemeral": kwargs.get("ephemeral", False),
    }
    embeds = list(kwargs.get("embeds") or [])
    if kwargs.get("embed") is not None:  # singular embed= kwarg
        embeds.insert(0, kwargs["embed"])
    if embeds:
        entry["embeds"] = [getattr(e, "to_dict", lambda: {"repr": repr(e)})() for e in embeds]
    return entry


class _MockMessage:
    """What discord.py returns from `send()`: something you can EDIT and DELETE.

    Returning None — which these mocks did — is not a harmless simplification: it is the
    difference between the command's real delivery path and its fallback. Measured on the
    host 2026-12-05, `/generate_image` ran its full production sequence and then logged
        final in-place edit failed ('NoneType' object has no attribute 'edit')
    and posted through the expired-window fallback instead. The emulator was exercising
    the wrong branch of every command that says "post a progress message, then edit it".
    """

    _next_id = 900000000

    def __init__(self, sink: list[dict[str, Any]], kind: str) -> None:
        _MockMessage._next_id += 1
        self.id = _MockMessage._next_id
        self.channel = None
        self.edits = 0
        self.deleted = False
        self._sink = sink
        self._kind = kind

    async def edit(self, content: str = "", **kwargs: Any) -> "_MockMessage":
        self.edits += 1
        entry = _make_entry(f"{self._kind}-edit", content, kwargs)
        entry["attachments"] = len(kwargs.get("attachments") or [])
        self._sink.append(entry)
        return self

    async def delete(self) -> None:
        self.deleted = True
        self._sink.append({"kind": f"{self._kind}-deleted", "content": ""})

    def __repr__(self) -> str:
        return f"<mock message {self.id} {self._kind} edits={self.edits}>"


class _Response:
    def __init__(self, sink: list[dict[str, Any]]) -> None:
        self._sink = sink
        self._done = False

    def is_done(self) -> bool:
        return self._done

    async def defer(self, **kwargs: Any) -> None:
        self._done = True
        self._sink.append({"kind": "deferred", "ephemeral": kwargs.get("ephemeral", False)})

    async def send_message(self, content: str = "", **kwargs: Any) -> _MockMessage:
        self._done = True
        self._sink.append(_make_entry("response", content, kwargs))
        return _MockMessage(self._sink, "response")


class _Followup:
    def __init__(self, sink: list[dict[str, Any]]) -> None:
        self._sink = sink

    async def send(self, content: str = "", **kwargs: Any) -> _MockMessage:
        self._sink.append(_make_entry("followup", content, kwargs))
        return _MockMessage(self._sink, "followup")


class _Channel:
    """A channel with an id, so commands that read `interaction.channel.id`
    (`/remind`, the session commands) run unattended. `send` records like the
    interaction's own reply surface, so a fallback channel post is captured too."""

    def __init__(self, channel_id: int, sink: list[dict[str, Any]]) -> None:
        self.id = channel_id
        self.name = "e2e-channel"
        self.guild = None
        self._sink = sink

    async def send(self, content: str = "", **kwargs: Any) -> _MockMessage:
        self._sink.append(_make_entry("channel", content, kwargs))
        return _MockMessage(self._sink, "channel")

    def __str__(self) -> str:
        return f"#e2e-channel({self.id})"

    __repr__ = __str__


class _Guild:
    def __init__(self, guild_id: int) -> None:
        self.id = guild_id
        self.name = "e2e-guild"
        self.me = None

    def get_channel(self, channel_id: int) -> Any:
        return None

    def __str__(self) -> str:
        return f"e2e-guild({self.id})"

    __repr__ = __str__


class MockInteraction:
    """Just enough of discord.Interaction for the command handlers."""

    def __init__(self, client: Any, guild_id: int, channel_id: int) -> None:
        self.client = client
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.user = _User()
        self._sink: list[dict[str, Any]] = []
        self.guild = _Guild(guild_id)
        self.channel = _Channel(channel_id, self._sink)
        self.channel.guild = self.guild
        self.response = _Response(self._sink)
        self.followup = _Followup(self._sink)

    @property
    def sent(self) -> list[dict[str, Any]]:
        return self._sink


def _unwrap_optional(annotation: Any) -> Any:
    """Optional[X] / X | None → X."""
    if get_origin(annotation) in (Union, _types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _coerce(value: str, annotation: Any) -> Any:
    """Convert a CLI string to the parameter's declared type."""
    if value == "None":
        return None
    annotation = _unwrap_optional(annotation)
    import discord.app_commands as app_commands

    # `count: app_commands.Range[int, 1, 25]` resolves (via get_type_hints) to a
    # RangeTransformer, not an int. Both Range params today are ints.
    try:
        from discord.app_commands.transformers import RangeTransformer
        if isinstance(annotation, RangeTransformer):
            return int(value)
    except Exception:  # pragma: no cover - private path; str fallback is harmless
        pass

    if annotation is app_commands.Choice[str]:
        return app_commands.Choice(name=value, value=value)
    if annotation is str:
        return value
    if annotation is int:
        return int(value)
    if annotation is float:
        return float(value)
    if annotation is bool:
        return value.lower() in ("1", "true", "yes")
    # Fallback: pass through as string
    return value


def _build_kwargs(callback: Any, opts: dict[str, str], ix: MockInteraction,
                  attachments: dict[str, Any] | None = None) -> dict[str, Any]:
    sig = inspect.signature(callback)
    # main.py uses `from __future__ import annotations` — raw signatures carry
    # STRING annotations; get_type_hints evaluates them against the module.
    try:
        hints = typing.get_type_hints(callback)
    except Exception:  # pragma: no cover - exotic annotations fall back to str
        hints = {}
    attachments = attachments or {}
    kwargs: dict[str, Any] = {"interaction": ix}
    for name, param in sig.parameters.items():
        if name == "interaction":
            continue
        if name in attachments:
            kwargs[name] = attachments[name]
        elif name in opts:
            kwargs[name] = _coerce(opts[name], hints.get(name, str))
        elif param.default is inspect.Parameter.empty:
            print(f"ERROR: missing required option: {name}", file=sys.stderr)
            raise SystemExit(2)
    return kwargs


async def _run(command_name: str, opts: dict[str, str],
               attachments: dict[str, Any] | None = None) -> int:
    name = command_name.lstrip("/")
    cmd = main.bot.tree.get_command(name)
    if cmd is None:
        available = ", ".join(sorted(c.name for c in main.bot.tree.get_commands()))
        print(f"ERROR: unknown command /{name}. Available: {available}", file=sys.stderr)
        return 2

    guild_id = int(os.environ.get("E2E_GUILD_ID", "999000001"))
    channel_id = int(os.environ.get("E2E_CHANNEL_ID", "999000001"))
    timeout = float(os.environ.get("E2E_TIMEOUT", "300"))

    ix = MockInteraction(main.bot, guild_id, channel_id)
    kwargs = _build_kwargs(cmd.callback, opts, ix, attachments)

    print(f"== e2e_emulate: invoking /{name} with {opts or '{}'}")
    t0 = time.monotonic()
    try:
        await asyncio.wait_for(cmd.callback(**kwargs), timeout=timeout)
    except asyncio.TimeoutError:
        print(f"ERROR: timed out after {timeout:.0f}s", file=sys.stderr)
        return 2
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001 — report any failure loudly
        log.exception("e2e_emulate: /%s failed", name)
        print(f"ERROR: /{name} raised {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    elapsed = time.monotonic() - t0

    print(f"-- /{name} completed in {elapsed:.1f}s; captured {len(ix.sent)} output(s):")
    for i, entry in enumerate(ix.sent, 1):
        kind = entry["kind"]
        content = entry.get("content", "")
        if len(content) > 2000:
            content = content[:2000] + f" …[truncated {len(content)} chars total]"
        print(f"  [{i}] {kind} (ephemeral={entry.get('ephemeral', False)}): {content!r}")
        for j, emb in enumerate(entry.get("embeds", []), 1):
            title = emb.get("title") or ""
            desc = str(emb.get("description") or "")[:500]
            print(f"      embed[{j}] title={title!r} description={desc!r}")

    if not ix.sent:
        print("WARNING: command completed but produced no captured output", file=sys.stderr)
        return 1
    return 0


def _output_text(entries: list[dict[str, Any]]) -> str:
    """Everything a scenario's `expect` may match: content + every embed field."""
    parts: list[str] = []
    for e in entries:
        parts.append(str(e.get("content") or ""))
        for emb in e.get("embeds") or []:
            parts.append(str(emb.get("title") or ""))
            parts.append(str(emb.get("description") or ""))
            for f in emb.get("fields") or []:
                parts.append(f"{f.get('name', '')} {f.get('value', '')}")
    return "\n".join(parts)


async def _run_all(tiers: tuple[str, ...], as_json: bool) -> int:
    """Drive every scenario whose tier is in *tiers*; report PASS/FAIL/SKIP."""
    try:
        from e2e_scenarios import TIERS, scenarios_for, skipped_for
    except ImportError:  # imported as `scripts.e2e_emulate` (a test) — same dir
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from e2e_scenarios import TIERS, scenarios_for, skipped_for

    bad_tiers = [t for t in tiers if t not in TIERS]
    if bad_tiers:
        print(f"ERROR: unknown tier(s) {bad_tiers}; known: {', '.join(TIERS)}", file=sys.stderr)
        return 2

    guild_id = int(os.environ.get("E2E_GUILD_ID", "999000001"))
    channel_id = int(os.environ.get("E2E_CHANNEL_ID", "999000001"))
    timeout = float(os.environ.get("E2E_TIMEOUT", "300"))

    def emit(line: str) -> None:
        # With --json stdout must be pure JSON, so progress goes to stderr (same
        # contract as scripts/host_gate.py).
        print(line, file=sys.stderr if as_json else sys.stdout, flush=True)

    rows: list[dict[str, Any]] = []
    for sc in scenarios_for(tiers):
        name = sc.command.lstrip("/")
        cmd = main.bot.tree.get_command(name)
        row: dict[str, Any] = {"command": sc.command, "tier": sc.tier,
                              "options": sc.options, "status": "", "reason": "",
                              "secs": 0.0}
        if cmd is None:
            row.update(status="FAIL", reason="command is not registered on the tree")
            rows.append(row)
            emit(f"  FAIL  {sc.command}  [{sc.tier}] — not registered")
            continue
        ix = MockInteraction(main.bot, guild_id, channel_id)
        attachments = {sc.attachment: attachment_for(sc.attachment_kind)} if sc.attachment else {}
        try:
            kwargs = _build_kwargs(cmd.callback, sc.options, ix, attachments)
        except SystemExit:
            row.update(status="FAIL", reason="could not build the options")
            rows.append(row)
            emit(f"  FAIL  {sc.command}  [{sc.tier}] — bad options")
            continue
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(cmd.callback(**kwargs), timeout=timeout)
            status, reason = "PASS", ""
        except asyncio.TimeoutError:
            status, reason = "FAIL", f"timed out after {timeout:.0f}s"
        except SystemExit as e:
            status, reason = "FAIL", f"SystemExit({e.code})"
        except BaseException as e:  # noqa: BLE001 — any failure is the finding
            log.exception("e2e_emulate: /%s failed", name)
            status, reason = "FAIL", f"{type(e).__name__}: {e}"
        row["secs"] = round(time.monotonic() - t0, 1)
        text = _output_text(ix.sent)
        if status == "PASS" and not ix.sent:
            status, reason = "FAIL", "completed but produced no captured output"
        if status == "PASS" and sc.expect and sc.expect.lower() not in text.lower():
            status, reason = "FAIL", f"expected {sc.expect!r} in the output"
        row.update(status=status, reason=reason, outputs=len(ix.sent))
        rows.append(row)
        emit(f"  {status:4}  {sc.command}  [{sc.tier}]  ({row['secs']}s)"
             + (f" — {reason}" if reason else ""))

    skipped = skipped_for(tiers)
    for sc in skipped:
        emit(f"  SKIP  {sc.command}  [{sc.tier}] — tier not enabled")

    passed = sum(1 for r in rows if r["status"] == "PASS")
    failed = [r for r in rows if r["status"] == "FAIL"]
    if as_json:
        # One marked line, not pure stdout: importing the bot prints its own
        # banner/logging to stdout, so a consumer greps for this prefix.
        print("SURFACE_JSON=" + _json.dumps({
            "results": rows, "passed": passed, "failed": len(failed),
            "tiers": list(tiers),
            "skipped": [{"command": s.command, "tier": s.tier} for s in skipped]},
            separators=(",", ":")))
    else:
        print(f"\n{passed}/{len(rows)} scenario(s) passed"
              + (f", {len(skipped)} skipped (tiers not enabled)" if skipped else ""))
        for r in failed:
            print(f"  FAILED  {r['command']} [{r['tier']}]: {r['reason']}")
    return 1 if failed else 0


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?",
                        help='slash command name, e.g. "/ai" or "item_stats"')
    parser.add_argument(
        "options",
        nargs="*",
        metavar="key=value",
        help="command options matching parameter names, e.g. message=\"ping\"",
    )
    parser.add_argument("--all", action="store_true",
                        help="drive the whole scenario table (scripts/e2e_scenarios.py)")
    parser.add_argument("--tiers", default=None,
                        help="comma-separated tiers for --all "
                             "(default: safe,chat,image; opt-in: mutating,heavy,paint)")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable result for --all")
    args = parser.parse_args()

    if args.all:
        from e2e_scenarios import DEFAULT_TIERS
        tiers = tuple(t.strip() for t in (args.tiers or ",".join(DEFAULT_TIERS)).split(",")
                      if t.strip())
        sys.exit(asyncio.run(_run_all(tiers, args.json)))

    if not args.command:
        parser.error("give a command, or --all")
    opts: dict[str, str] = {}
    for item in args.options:
        if "=" not in item:
            parser.error(f"option must be key=value, got: {item!r}")
        k, v = item.split("=", 1)
        opts[k.strip()] = v

    sys.exit(asyncio.run(_run(args.command, opts)))


if __name__ == "__main__":
    # NB: named `cli`, not `main` — a top-level function called `main` would
    # shadow the imported bot module (`import main`) inside this file.
    cli()
