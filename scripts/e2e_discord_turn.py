#!/usr/bin/env python3
"""Send REAL prefix traffic at the live bot and verify the FINAL answer — the repeatable
form of the hand-typed check in ``docs/internal/quality/P17_live_checkpoint.md`` §4.4.

Why not ``e2e_discord_spike.py``: that script returns the first message the bot posts after
the driver's, and on a slow turn the first message is the **progress post** ("🧠 Thinking…
(45s)" / "✍️ Writing…"), which the bot later deletes and replaces with the real answer. A
"reply received" verdict off that placeholder measures nothing. This script:

  * resolves the channel by NAME and **refuses any channel that is not the allowed one**
    (default ``#private-bot``) — a driver that posts a test prompt into a channel with other
    people in it pings them, and that must not be a possible command line;
  * sends ``!ai <text>`` as a SECOND bot account (``E2E_DRIVER_TOKEN``), because the target
    bot ignores messages authored by itself;
  * polls until the bot's answer is STABLE: placeholders are ignored, the deleted progress
    post disappears by itself, and every part of a multi-message reply is collected;
  * reports what arrived (content, embeds, part markers) and, with ``--expect``, whether a
    required substring is in it;
  * ``--json`` prints one ``TURN_JSON={…}`` line for a machine reader (host_gate, a log
    sweep, CI on a machine that can reach discord.com).

Usage (host or sandbox — anything that can reach discord.com; no Docker involved):

    python scripts/e2e_discord_turn.py --text "ping"
    python scripts/e2e_discord_turn.py --text "Who is Boss Frey?" --expect "Boss Frey"
    python scripts/e2e_discord_turn.py --text "ping" --text "How does Sneak Attack work?"

Exit codes: 0 = the bot answered every turn (and every --expect matched), 1 = no answer /
missing substring, 2 = setup error (no driver token, wrong channel, HTTP).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
from typing import Any

import httpx
from dotenv import load_dotenv

API = "https://discord.com/api/v10"

#: The ONLY channel a driver turn may post into. The owner's rule: a test prompt must not
#: ping anyone, and `#private-bot` is the channel built for exactly this.
DEFAULT_CHANNEL = "private-bot"

#: `commands/ai_command.py::_TurnProgress._render` — deleted when the answer lands, so a
#: reply list that still contains one is an unfinished turn, not a short answer.
_PLACEHOLDER = re.compile(r"^\s*(🧠|✍️)\s*(Thinking|Writing)…", re.UNICODE)

#: `utils/response_splitter.py` stamps each part of a long answer.
_PART = re.compile(r"^\s*\[\d+/\d+\]", re.MULTILINE)


def _load_env() -> None:
    load_dotenv()
    if not os.environ.get("DISCORD_BOT_TOKEN"):
        load_dotenv(pathlib.Path(__file__).resolve().parent.parent / ".env")


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bot {token}", "Content-Type": "application/json"}


class Client:
    def __init__(self, token: str) -> None:
        self.http = httpx.Client(base_url=API, headers=_headers(token), timeout=30)

    def get(self, path: str, **params: Any) -> Any:
        return self._check(self.http.get(path, params=params or None))

    def post(self, path: str, payload: dict) -> Any:
        return self._check(self.http.post(path, json=payload))

    @staticmethod
    def _check(r: httpx.Response) -> Any:
        if r.status_code >= 400:
            raise SystemExit(f"HTTP {r.status_code} on {r.request.method} "
                             f"{r.request.url.path}: {r.text[:400]}")
        return r.json() if r.text else None


def resolve_channel(cli: Client, guild_id: int, wanted: str, *, allow_other: bool) -> dict:
    """The target channel, by name — and a refusal if it is not the allowed one."""
    env_id = os.environ.get("E2E_CHANNEL_ID")
    channels = cli.get(f"/guilds/{guild_id}/channels")
    text_channels = [c for c in channels if str(c.get("type")) == "0"]
    if env_id:
        match = [c for c in text_channels if str(c["id"]) == str(env_id)]
        if not match:
            raise SystemExit(f"E2E_CHANNEL_ID={env_id} is not a text channel of guild {guild_id}")
        target = match[0]
    else:
        match = [c for c in text_channels if c["name"].lower() == wanted.lower()]
        if not match:
            names = sorted(c["name"] for c in text_channels)
            raise SystemExit(f"no text channel named {wanted!r} in guild {guild_id}. "
                             f"Available: {', '.join(names) or '(none)'}")
        target = match[0]
    if target["name"].lower() != wanted.lower() and not allow_other:
        raise SystemExit(
            f"REFUSED: resolved #{target['name']}, but only #{wanted} may be used for driver "
            f"traffic (a test prompt in another channel pings real people). Pass "
            f"--allow-other-channel only if that channel is yours to use.")
    return target


def wait_for_answer(cli: Client, channel_id: int, channel_name: str, bot_id: str,
                    after_id: str, *, timeout: float, settle: float) -> tuple[list[dict], float]:
    """Poll until the bot's answer is stable; return (final messages, latency seconds).

    "Stable" means: at least one non-placeholder bot message exists and its set of ids +
    contents has not changed for *settle* seconds. Deleting the progress post is a change, so
    a turn that is still writing is never mistaken for a finished one.
    """
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    first_answer_at: float | None = None
    seen: dict[str, str] = {}
    last_change = time.monotonic()
    while time.monotonic() < deadline:
        batch = cli.get(f"/channels/{channel_id}/messages", after=after_id, limit=100) or []
        finals = {}
        for m in batch:
            if m.get("author", {}).get("id") != bot_id:
                continue
            content = m.get("content") or ""
            if _PLACEHOLDER.match(content):
                continue
            finals[m["id"]] = content
        if finals.keys() != seen.keys() or any(finals[k] != seen.get(k) for k in finals):
            seen = finals
            last_change = time.monotonic()
            if finals and first_answer_at is None:
                first_answer_at = last_change - started
        if finals and time.monotonic() - last_change >= settle:
            ordered = [m for m in batch if m["id"] in finals]
            ordered.sort(key=lambda m: int(m["id"]))
            return ordered, (first_answer_at if first_answer_at is not None else time.monotonic() - started)
        time.sleep(2)
    ordered = [m for m in (cli.get(f"/channels/{channel_id}/messages", after=after_id, limit=100) or [])
               if m.get("author", {}).get("id") == bot_id and m["id"] in seen]
    ordered.sort(key=lambda m: int(m["id"]))
    return ordered, (time.monotonic() - started)


def _embed_text(embed: dict) -> str:
    """Everything a human reads in an embed.

    The long-answer path puts the body in FIELDS (``utils/response_splitter`` fills the
    description, then adds every further part as a field with an empty name), so reading
    only title+description measured a 5 000-character rules answer as "61 chars" — the
    first host run of this script did exactly that and reported it as a complete answer.
    """
    pieces = [str(embed.get("title") or ""), str(embed.get("description") or "")]
    for field in embed.get("fields") or []:
        name = str(field.get("name") or "").strip()
        value = str(field.get("value") or "").strip()
        if name:
            pieces.append(f"{name}\n{value}" if value else name)
        elif value:
            pieces.append(value)
    return "\n".join(p for p in pieces if p).strip()


def _describe(messages: list[dict]) -> tuple[str, list[str], bool]:
    """(joined content, embed texts, had_part_markers)."""
    parts: list[str] = []
    embeds: list[str] = []
    for m in messages:
        content = (m.get("content") or "").strip()
        if content:
            parts.append(content)
        for e in m.get("embeds") or []:
            text = _embed_text(e)
            if text:
                embeds.append(text)
    had_parts = any(_PART.search(p) for p in parts + embeds)
    return "\n".join(p for p in parts if p), embeds, had_parts


def main(argv: list[str] | None = None) -> int:
    _load_env()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", action="append", required=True,
                        help="prompt for one prefix turn (repeatable: turns run in order)")
    parser.add_argument("--channel", default=os.environ.get("E2E_CHANNEL_NAME", DEFAULT_CHANNEL),
                        help=f"channel NAME the turn may post into (default: {DEFAULT_CHANNEL}); "
                             f"anything else is refused")
    parser.add_argument("--allow-other-channel", action="store_true",
                        help="lift the #private-bot-only refusal (only for a channel you own)")
    parser.add_argument("--expect", action="append", default=[],
                        help="substring the answer must contain (repeatable)")
    parser.add_argument("--timeout", type=float,
                        default=float(os.environ.get("E2E_TIMEOUT", "240")),
                        help="seconds to wait for each turn's answer (default 240)")
    parser.add_argument("--settle", type=float, default=6.0,
                        help="seconds without a change before the answer is final (default 6)")
    parser.add_argument("--json", action="store_true", help="emit one TURN_JSON=… line")
    args = parser.parse_args(argv)

    target_token = os.environ.get("DISCORD_BOT_TOKEN")
    driver_token = os.environ.get("E2E_DRIVER_TOKEN")
    if not target_token:
        raise SystemExit("DISCORD_BOT_TOKEN not set (checked .env)")
    if not driver_token:
        raise SystemExit("E2E_DRIVER_TOKEN not set — prefix mode needs a SECOND bot account, "
                         "because the target bot ignores messages authored by itself. See "
                         "docs/e2e-testing.md §2 for the 2-minute setup.")
    if driver_token == target_token:
        raise SystemExit("E2E_DRIVER_TOKEN equals DISCORD_BOT_TOKEN: the bot ignores its own "
                         "messages, so this would wait for an answer that cannot come.")

    cli = Client(target_token)
    me = cli.get("/users/@me")
    bot_id = me["id"]
    guilds = cli.get("/users/@me/guilds") or []
    if not guilds:
        raise SystemExit("bot is a member of no guilds")
    # The driver channel lives in the guild that HAS it; try each, in order.
    channel: dict | None = None
    for guild in guilds:
        try:
            channel = resolve_channel(cli, int(guild["id"]), args.channel,
                                      allow_other=args.allow_other_channel)
            break
        except SystemExit as exc:
            if len(guilds) == 1:
                raise SystemExit(str(exc))
    if channel is None:
        raise SystemExit(f"no #{args.channel} in any of the bot's guilds")
    channel_id, channel_name = channel["id"], channel["name"]

    driver = Client(driver_token)
    prefix = os.environ.get("BOT_PREFIX", "!ai")
    turns: list[dict[str, Any]] = []
    ok = True

    if not args.json:
        print(f"target bot={me.get('global_name') or me['username']} ({bot_id})  "
              f"channel=#{channel_name} ({channel_id})", flush=True)

    for text in args.text:
        prompt = f"{prefix} {text}"
        sent = driver.post(f"/channels/{channel_id}/messages", {"content": prompt})
        turn: dict[str, Any] = {"text": text, "sent_id": sent["id"], "parts": 0, "embeds": 0,
                                "chars": 0, "latency_s": None, "multi_part": False,
                                "missing": [], "ok": False, "preview": ""}
        messages, latency = wait_for_answer(cli, channel_id, channel_name, bot_id, sent["id"],
                                            timeout=args.timeout, settle=args.settle)
        body, embeds, had_parts = _describe(messages)
        turn.update(parts=len(messages), embeds=len(embeds), chars=len(body) + sum(map(len, embeds)),
                    latency_s=round(latency, 1), multi_part=had_parts,
                    preview=(body or (embeds[0] if embeds else ""))[:400])
        missing = [w for w in args.expect if w.lower() not in (body + "\n" + "\n".join(embeds)).lower()]
        turn.update(missing=missing, ok=bool(messages) and not missing)
        turns.append(turn)
        ok = ok and turn["ok"]
        if not args.json:
            if not messages:
                print(f"  NO ANSWER within {args.timeout:.0f}s for {text!r}", file=sys.stderr)
                continue
            print(f"  {text!r} -> {len(messages)} message(s), {len(embeds)} embed(s), "
                  f"{turn['chars']} chars in {latency:.1f}s"
                  + (" (multi-part)" if had_parts else ""))
            print(f"    {turn['preview'][:300]}")
            for word in missing:
                print(f"    MISSING expected text: {word!r}", file=sys.stderr)

    summary = {"ok": ok, "channel": f"#{channel_name}", "channel_id": channel_id,
               "turns": turns,
               "failed": [t["text"] for t in turns if not t["ok"]]}
    print("TURN_JSON=" + json.dumps(summary, separators=(",", ":")), file=sys.stdout, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
