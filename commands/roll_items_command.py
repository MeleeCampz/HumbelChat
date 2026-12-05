"""/roll_items — random item table rolls with item page links (+ CR scaling)."""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

import discord

from bot_core import channel_delivery as cd
from bot_core import item_state, item_tables, roll_buttons

log = logging.getLogger("bot.roll_items_command")


def _reply(text: str) -> str:
    """An error/plain reply that survives the plain-message cap, mentions inert."""
    return cd.fit_text(text, cd.MESSAGE_TEXT_CHARS)


def _user_text(text: object, limit: int = 80) -> str:
    """Text this bot did not write (a table name, a CR string, a CSV cell)."""
    s = cd.safe_text(text)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _fmt_cr(value: float) -> str:
    """Render a CR float D&D-style: 2.0 → '2', 0.5 → '1/2', 6.5 → '6 1/2'."""
    if value == int(value):
        return str(int(value))
    whole = int(value)
    frac = value - whole
    for denom in (2, 4, 8):
        num = frac * denom
        if abs(num - round(num)) < 1e-9:
            n = int(round(num))
            return f"{whole} {n}/{denom}" if whole else f"{n}/{denom}"
    return f"{value:g}"


def _build_embeds(
    title: str,
    rolled: list[item_tables.Item],
    footer: str | None = None,
    *,
    buttons_cut: int = 0,
    total_rolled: int | None = None,
) -> list[discord.Embed]:
    """One embed per 25 items, each inside Discord's own embed caps.

    An embed holds 25 fields and a message holds 6000 characters of embed text;
    both are enforced server-side, so a roll that produced more items than one
    embed can carry used to answer "Item rolling failed unexpectedly — check the
    bot logs" about a roll that had already worked (P8 §K/§L). Nothing is
    dropped here: the items continue in follow-up embeds.
    """
    title = cd.clamp_field(_user_text(title, 200), cd.EMBED_TITLE_CHARS)
    chunks = [
        rolled[i : i + cd.EMBED_MAX_FIELDS]
        for i in range(0, max(1, len(rolled)), cd.EMBED_MAX_FIELDS)
    ]
    embeds: list[discord.Embed] = []
    for n, chunk in enumerate(chunks):
        embed = discord.Embed(
            title=title if n == 0 else cd.clamp_field(f"{title} (continued {n + 1})", cd.EMBED_TITLE_CHARS),
            color=discord.Color.gold(),
        )
        for item in chunk:
            label = cd.clamp_field(
                _item_label(item),
                cd.EMBED_FIELD_NAME_CHARS,
            )
            link = f"[Item page]({item.url})" if item.url else ""
            value = cd.clamp_with_tail(_user_text(item.notes, 4000), link, cd.EMBED_FIELD_VALUE_CHARS)
            if link and item.notes:
                value = f"{link}\n{value}"
            elif link:
                value = link
            embed.add_field(name=label, value=value or "—", inline=False)
        if n == 0 and (footer or buttons_cut):
            parts = [p for p in (footer or "", _budget_note(buttons_cut, total_rolled)) if p]
            embed.set_footer(text=cd.clamp_field(" — ".join(parts), 2048))
        embeds.append(embed)
    return embeds


def _item_label(item: item_tables.Item) -> str:
    label = f"**{_user_text(item.name, 120)}**"
    if item.rarity:
        label += f" — {_user_text(item.rarity, 40)}"
    if item.price_gp is not None:
        label += f" ({item.price_gp:,} gp)"
    return label


def _budget_note(buttons_cut: int, total_rolled: int | None) -> str:
    """Say what the component limit could not carry, in the reply itself."""
    if not buttons_cut:
        return ""
    total = total_rolled if total_rolled is not None else buttons_cut
    return (
        f"{total} items rolled, {buttons_cut} without a button "
        f"(Discord allows {roll_buttons.MAX_COMPONENTS} per message)"
    )


def _exhausted_error(scope: str, rarity: str | None) -> str:
    what = f"no {rarity} items in {scope}" if rarity else f"all items in {scope}"
    return _reply(
        f"Pool exhausted — {what} have already been rolled. "
        "Use `/reset_rolls` to put them back."
    )


async def handle_roll_items_command(
    interaction: discord.Interaction,
    table: str | None = None,
    count: int = 3,
    cr: str | None = None,
    rarity: str | None = None,
    consume: bool = False,
) -> None:
    """Roll random items from one CSV table in ``ITEMS_DIR``.

    ``table`` omitted → the default table (``DEFAULT_ITEM_TABLE``, usually
    ``magic_items``). ``cr`` (optional) overrides ``count`` and filters by the
    tier's rarities; ``rarity`` (optional) filters plain rolls only.
    ``consume`` (default off): when on, already-consumed items are excluded
    from the roll and the rolled items are marked as consumed — they stay out
    until cleared with ``/reset_rolls``. When off, the roll is pure random
    from the full table and pool state is not touched at all.
    """
    if table:
        table = table.strip() or None
    if not table:
        # Omitted table → the configured default (read at call time so tests
        # can monkeypatch it). Every roll is from exactly one table.
        from config import settings
        table = settings.DEFAULT_ITEM_TABLE
    if rarity:
        rarity = rarity.strip().lower() or None
    count = max(1, int(count))
    await interaction.response.defer()

    def _roll() -> dict[str, Any]:
        """Runs off the event loop; returns a plain-serializable result dict."""
        # First use: copy the built-in sample tables into ITEMS_DIR so the
        # user can edit them in place (existing files are never touched).
        item_tables.seed_from_samples()
        if not item_tables.list_tables():
            return {
                "ok": False,
                "error": _reply(
                    "No item tables found — add CSV files to `data/items/` (see docs/item-rolls.md)."
                ),
            }
        scope = table
        rng = random.Random()
        try:
            items = item_tables.load_items(table)
            if consume:
                # Only consuming rolls touch pool state (prune stale entries
                # first so deleted rows never wedge the pool).
                item_state.prune(items)

            if cr is not None:
                cr_value = item_tables.parse_cr(cr)
                # Per-table curve first (<table>_tiers.csv), shared fallback.
                tiers = item_tables.load_cr_tiers(table)
                if not tiers:
                    raise item_tables.NoCrTiersError("no CR tiers configured")

                if consume:
                    available, total = item_state.exclude_consumed(items)
                    if not available:
                        return {"ok": False, "error": _exhausted_error(scope, None)}
                else:
                    available, total = items, len(items)
                rolled, tier, exhausted = item_tables.roll_for_cr(
                    cr_value, available, tiers, rng=rng
                )
                by_rarity: dict[str, int] = {}
                for item in rolled:
                    by_rarity[item.rarity] = by_rarity.get(item.rarity, 0) + 1
                breakdown = ", ".join(f"{r} ×{n}" for r, n in sorted(by_rarity.items()))
                footer_parts = [
                    f"CR {_fmt_cr(cr_value)} → tier (min CR {_fmt_cr(tier.min_cr)}): {breakdown}"
                ]
                priced = [i.price_gp for i in rolled if i.price_gp is not None]
                if priced:
                    footer_parts.append(f"~{sum(priced):,} gp total")
                if exhausted:
                    footer_parts.append(f"some rarities ran out of items in {scope}")
                if consume:
                    footer_parts.append(
                        f"{len(available) - len(rolled)} of {total} remaining in {scope}"
                    )
                return {
                    "ok": True,
                    "title": f"🎲 Random items from {scope} (CR {_fmt_cr(cr_value)})",
                    "items": rolled,
                    "footer": " — ".join(footer_parts),
                    "consume": rolled if consume else None,
                }

            pool = items
            if rarity is not None:
                pool = [i for i in items if i.rarity == rarity]
                if not pool:
                    have = sorted({i.rarity for i in items})
                    return {
                        "ok": False,
                        "error": _reply(
                            f"No `{rarity}` items in {scope}. "
                            f"Rarities available: {', '.join(have) or 'none'}."
                        ),
                    }
            if consume:
                available, total = item_state.exclude_consumed(pool)
                if not available:
                    return {"ok": False, "error": _exhausted_error(scope, rarity)}
            else:
                available, total = pool, len(pool)
            rolled, exhausted = item_tables.roll_items(available, count, rng=rng)
            # With a rarity filter the remaining clause refers to the filtered
            # subset — say so explicitly.
            roll_scope = f"{scope} ({rarity})" if rarity is not None else scope
            footer_parts = []
            if exhausted:
                footer_parts.append(f"only {len(rolled)} item(s) available in {roll_scope}")
            if consume:
                footer_parts.append(
                    f"{len(available) - len(rolled)} of {total} remaining in {roll_scope}"
                )
            return {
                "ok": True,
                "title": f"🎲 Random items from {scope}",
                "items": rolled,
                "footer": " — ".join(footer_parts),
                "consume": rolled if consume else None,
            }
        except item_tables.NoCrTiersError:
            return {
                "ok": False,
                "error": _reply(
                    f"No CR tier table found for `{scope}` — expected "
                    f"`data/items/{item_tables.tier_filename(scope)}` (falls back to "
                    f"`cr_tiers.csv`), with columns `min_cr, rarities` "
                    "(rarities = per-rarity ranges like `common:3-4;rare:1-2`)."
                ),
            }
        except item_tables.ItemTableError as exc:
            return {"ok": False, "error": _reply(f"Item table problem — {exc}")}
        except LookupError:
            tables = item_tables.list_tables()
            avail = ", ".join(f"`{t}`" for t in tables) or "*(none — add CSVs to `data/items/`)*"
            return {"ok": False, "error": _reply(f"No table named `{_user_text(table)}`. Available tables: {avail}.")}
        except ValueError as exc:
            if cr is not None and "CR" in str(exc):
                return {
                    "ok": False,
                    "error": _reply(
                        f"Couldn't parse CR `{_user_text(cr, 40)}` — use e.g. `4` or `1/2`."
                    ),
                }
            return {"ok": False, "error": _reply(f"Roll failed: {exc}")}

    try:
        result = await asyncio.to_thread(_roll)
        if not result["ok"]:
            await interaction.followup.send(result["error"])
            return
        pairs: list[tuple[str, str]] = [
            # Canonical table stem from the loaded Item (not the raw user
            # string) — item_state keys and button custom_ids must agree, or
            # rehydrated/toggled buttons render with the wrong 🚫/↩️ state
            # (code review §1.2).
            (i.table, i.name)
            for i in result["items"]
        ]
        # Discord allows 25 components per message and a CR tier may lawfully
        # ask for more items than that; the roll already happened, so the reply
        # carries every item (paginated embeds) and says which ones got no
        # button (P8 §I).
        pairs, buttons_cut = roll_buttons.cap_entries(pairs)
        # Per-item toggle buttons. For consume rolls the rolled items are
        # shown as already-consumed (↩️) even though the state write happens
        # after the send lands — a failed send loses nothing.
        # Built on the loop thread on purpose — see build_view's docstring:
        # views created outside a running event loop never dispatch clicks.
        view = roll_buttons.build_view(
            pairs, set(pairs) if result.get("consume") else None
        )
        embeds = _build_embeds(
            result["title"],
            result["items"],
            result["footer"],
            buttons_cut=buttons_cut,
            total_rolled=len(result["items"]),
        )
        sent = await interaction.followup.send(
            embed=embeds[0],
            view=view,
            wait=True,  # we need the returned message id for the button record
        )
        for embed in embeds[1:]:
            await interaction.followup.send(embed=embed)
        # Consume only after the reply landed — a failed send loses nothing.
        if result.get("consume"):
            await asyncio.to_thread(item_state.consume, result["consume"])
        try:
            await asyncio.to_thread(roll_buttons.record_roll_message, sent.channel.id, sent.id, pairs)
        except OSError:
            log.warning("roll_items: could not persist button record for message %s", sent.id)
    except Exception:
        log.exception("roll_items: unexpected error")
        try:
            await interaction.followup.send(
                "Item rolling failed unexpectedly — check the bot logs."
            )
        except Exception as exc:  # noqa: BLE001 - last-resort, nothing left to do
            log.debug("roll_items: the error notice could not be delivered either: %r", exc)
