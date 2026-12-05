#!/usr/bin/env python3
"""Offline rehearsal of the P11 image pipeline — the whole chain, no GPU.

Unit tests check a function in isolation. This drives the chain the bot actually
runs, with the two halves wired to each other:

    request -> rewrite (a stubbed chat model answers an <image_plan>)
            -> bot_core.image_prompt composes the prompt
            -> bot_core.image_backend switches the card (stubbed gpu-switch
               helper + Studio status, served as REAL httpx.Response objects)
            -> generation (stubbed image backend)
            -> rag restore + the retrieval notification
            -> bot_core.session_images paints a batch under one progress message

Every network-shaped reply is a real ``httpx.Response``, so the verdict parsing
and JSON handling exercised here is the shipped code, not a mock of it. Nothing
opens a socket, touches the 4070, or needs Docker — run it in the sandbox.

    python3 scripts/qa_p11_image_rehearsal.py [--verbose]

Exit 0 when every check holds, 1 when one fails.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402
from urllib.parse import urlparse  # noqa: E402
from openai import APIConnectionError  # noqa: E402

from bot_core import images as I  # noqa: E402

try:                      # the P11 shape: prompt pipeline and card backend apart
    from bot_core import image_backend as B  # noqa: E402
except ImportError:       # the pre-split shape: both live in bot_core/images.py
    B = I

# v2: the contract asks for a TYPED scene (setting + beats); the renderer writes the
# sentence. The rehearsal's plans use that shape so the live stack is exercised the way
# the model is now instructed.
PLAN_SETA = ('<image_plan>\n{"setting": {"place": "on the old arched bridge", '
             '"time": "at dusk"}, "beats": [{"who": "Seta Onix", "verb": "draws", '
             '"object": "her bow", "manner": "chin tucked"}], '
             '"figures": [{"name": "Seta Onix", "pose": "drawing her bow"}], '
             '"lighting": "cold moonlight"}\n</image_plan>')
PLAN_BOSS = ('<image_plan>\n{"scene": "Boss Frey blocks the path", "figures": '
             '[{"name": "Boss Frey", "pose": "brandishing an axe"}], '
             '"lighting": "cold moonlight"}\n</image_plan>')
PLAN_COLLECTIVE = ('<image_plan>\n{"scene": "die ganze Gruppe stellt sich Boss Frey '
                   'in den Weg", "figures": [{"name": "Seta Onix", "pose": "drawing '
                   'her bow"}], "lighting": "dappled forest light"}\n</image_plan>')
PROSE_ANSWER = ("Semi-realistic fantasy illustration — detailed fur and feather "
                "texture, natural light, storybook charm. A lantern on a mossy "
                "bridge at night.")


class ChatModel:
    """Stub of the CHAT backend: answers the rewrite with canned text."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.users: list[str] = []

    def client(self) -> Any:
        cli = MagicMock()

        async def create(**kw: Any):
            for m in kw.get("messages") or []:
                if isinstance(m, dict) and m.get("role") == "user":
                    self.users.append(str(m.get("content")))
            text = self.answers.pop(0) if len(self.answers) > 1 else (
                self.answers[0] if self.answers else "")
            return MagicMock(choices=[MagicMock(message=MagicMock(content=text))])

        cli.chat.completions.create = AsyncMock(side_effect=create)
        return cli


class Recorder:
    """Stand-in for ``httpx.AsyncClient``: a NEW handle per construction, and a
    handle that refuses requests once its block has exited — because that is what
    httpx does (RuntimeError: "Cannot send a request, as the client has been
    closed"), and "the unload was issued on a closed client" is one of the defects
    this rehearsal exists to catch. Every call is logged to one shared list."""

    def __init__(self, router) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.router = router

    def client(self, *a: Any, **kw: Any) -> "Handle":
        return Handle(self.router, self.calls)

    def paths(self) -> list[str]:
        return [f"{m} {urlparse(u).path}" for m, u, _ in self.calls]

    def count(self, needle: str) -> int:
        return sum(1 for _, u, _ in self.calls if needle in urlparse(u).path)

    def switches(self, mode: str) -> int:
        """POST /mode {"mode": X} — a real switch IN or OUT, not the GET probe."""
        return sum(1 for m, u, p in self.calls
                   if m == "POST" and urlparse(u).path.endswith("/mode")
                   and (p or {}).get("mode") == mode)


class Handle:
    """One httpx.AsyncClient. Closed after its `async with` block — like the real one."""

    def __init__(self, router, log: list) -> None:
        self.router = router
        self.log = log
        self.closed = False

    async def __aenter__(self) -> "Handle":
        self.closed = False
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        self.closed = True
        return False

    async def request(self, method: str, url: str, **kw: Any) -> httpx.Response:
        if self.closed:
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        self.log.append((method, url, kw.get("json")))
        return self.router(method, url, kw.get("json"), len(self.log))

    async def get(self, url: str, **kw: Any) -> httpx.Response:
        return await self.request("GET", url, **kw)

    async def post(self, url: str, **kw: Any) -> httpx.Response:
        return await self.request("POST", url, **kw)


def resp(payload: Any, status: int = 200, *, raw: bytes | None = None) -> httpx.Response:
    """A REAL httpx.Response: .json()/.text/.raise_for_status() behave like the wire."""
    body = raw if raw is not None else json.dumps(payload).encode()
    r = httpx.Response(status, content=body, request=httpx.Request("GET", "http://stub"))
    r.headers["content-type"] = "application/json"
    return r


class Card:
    """The 4070 side of the world: helper + Studio + the diffusion job, stubbed."""

    def __init__(self, *, stuck: bool = False) -> None:
        self.mode = "rag"
        self.stuck = stuck            # claims residency until an unload clears it
        self.unloaded = False
        self.status_checks = 0
        self.sleeps: list[float] = []
        self.rec = Recorder(self._route)
        self.generated: list[dict] = []

    # — the fake asyncio: real everything, recorded sleep durations —
    class _AsyncioProxy:
        def __init__(self, real, sink: list[float]) -> None:
            self._real = real
            self._sink = sink

        def __getattr__(self, name: str):
            return getattr(self._real, name)

        async def sleep(self, delay: float) -> None:
            self._sink.append(delay)
            await self._real.sleep(0.002)   # let a deadline actually pass

    def _route(self, method: str, url: str, payload: Any, n: int) -> httpx.Response:
        path = urlparse(url).path
        if path.endswith("/mode"):
            if method == "POST":
                self.mode = (payload or {}).get("mode", self.mode)
                return resp({"ok": True, "mode": self.mode,
                             "image_mode": self.mode == "image",
                             "rag_mode": self.mode == "rag",
                             "detail": f"now {self.mode}"})
            return resp({"mode": self.mode})
        if path.endswith("/status"):
            self.status_checks += 1
            # stuck == Studio's slot bookkeeping claims the model will be ready
            # but it never does, until something clears the slot
            return resp({"loaded": (not self.stuck) or self.unloaded,
                         "resident_mib": 12456})
        if path.endswith("/load"):
            return resp({"ok": True, "loaded": True})
        if path.endswith("/unload"):
            # A clear leaves the slot EMPTY: the next attempt still has to load.
            # Staying stuck is what makes the retry timing observable.
            return resp({"ok": True, "unloaded": True})
        return resp({}, 404)

    def image_client(self) -> Any:
        cli = MagicMock()

        async def generate(**kw: Any):
            if str(kw.get("prompt", "")).startswith("boom"):
                # the failure mode §E is about: a connection-level error
                raise APIConnectionError(request=None)
            self.generated.append(dict(kw))
            return MagicMock(data=[MagicMock(b64_json=base64.b64encode(b"icepaint").decode())])

        cli.images.generate = AsyncMock(side_effect=generate)
        return cli

    def install(self, mp: "MP") -> None:
        mp.setattr(B, "httpx.AsyncClient", self.rec.client)
        mp.setattr(B, "_image_client", self.image_client)
        mp.setattr(B, "GPU_SWITCH_URL", "http://gpu-switch-stub:8888")
        mp.setattr(B, "IMAGE_LOAD_TIMEOUT_S", 0.02)
        mp.setattr(B, "IMAGE_MODE_HOLD_S", 0.0)
        mp.setattr(B, "asyncio", self._AsyncioProxy(asyncio, self.sleeps))
        B.CARD.reset()
        
        B._gen_lock = asyncio.Lock()


class MP:
    """Minimal monkeypatch: setattr with restore."""

    def __init__(self) -> None:
        self.saved: list[tuple[Any, str, Any]] = []

    def setattr(self, obj: Any, name: str, value: Any) -> None:
        target = obj
        parts = name.split(".")
        for p in parts[:-1]:
            target = getattr(target, p)
        leaf = parts[-1]
        self.saved.append((target, leaf, getattr(target, leaf)))
        setattr(target, leaf, value)

    def undo(self) -> None:
        for obj, name, value in reversed(self.saved):
            setattr(obj, name, value)
        self.saved.clear()


class Report:
    def __init__(self, verbose: bool = False) -> None:
        self.ok = 0
        self.bad = 0
        self.na = 0
        self.verbose = verbose

    def check(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.ok += 1
            print(f"  ok   {name}")
            if self.verbose and detail:
                print(f"       ({detail})")
        elif cond is None:
            self.na += 1
            print(f"  n/a  {name}{(' — ' + detail) if detail else ''}")
        else:
            self.bad += 1
            print(f"  FAIL {name}{(' — ' + detail) if detail else ''}")


class Chan:
    """A channel that records what the batch delivered."""

    id = 1

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.edits = 0
        self.deleted = 0

    async def send(self, content: str = "", **kw: Any):
        self.sent.append(content)
        chan = self

        class Msg:
            async def edit(_s, content: str = "", **k: Any):
                chan.edits += 1

            async def delete(_s):
                chan.deleted += 1

        return Msg()


async def logged(coro) -> tuple[Any, list[str]]:
    """Run a coroutine, capturing what bot_core.image_backend logged."""
    out: list[str] = []

    class Cap(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            out.append(record.getMessage())

    h = Cap()
    B.log.addHandler(h)
    try:
        try:
            value = await coro
        except BaseException as exc:      # reported, not swallowed by the harness
            value = exc
        return value, out
    finally:
        B.log.removeHandler(h)


def with_chat(mp: "MP", answers: list[str]) -> ChatModel:
    """Point the rewrite at a stubbed chat model (the 5070 is never contacted)."""
    model = ChatModel(answers)
    mp.setattr(I, "_chat_client", model.client)
    return model


async def main(verbose: bool) -> int:
    from kb.retrievers import get_gpu_mode
    rep = Report(verbose)

    # ── 1. the prompt pipeline: plan in, composed prompt out, card untouched ──
    mp = MP()
    card = Card()
    card.install(mp)
    model = with_chat(mp, [PLAN_SETA])
    prompt = await I.prepare_prompt("seta am brunnen, bow in hand")
    rep.check("the plan becomes a composed prompt (count line, identity first)",
              "Seta Onix" in prompt and "Exactly 1 named figure" in prompt,
              f"{len(prompt)} chars")
    anchors = I._load_anchors()
    seta = anchors.get("Seta Onix")
    body = (seta.fields.get("body") or "") if seta else ""
    rep.check("the vault's own Visual Anchor wording is painted verbatim",
              bool(body) and body.split(",")[0].strip() in prompt,
              repr(body[:50]))
    rep.check("rewriting touches neither the helper nor the card",
              card.rec.calls == [] and card.generated == [])
    mp.undo()

    # ── 2. one generation window: switch in, paint, restore, tell retrieval ──
    mp = MP()
    card = Card()
    card.install(mp)
    with_chat(mp, [PLAN_SETA])
    prompt = await I.prepare_prompt("seta am brunnen, bow in hand")
    png = await B.generate_image(prompt)
    rep.check("one window: the card is switched in and back out exactly once",
              card.rec.switches("image") == 1 and card.rec.switches("rag") == 1
              and card.mode == "rag",
              " | ".join(card.rec.paths()))
    rep.check("PNG bytes come back", isinstance(png, (bytes, bytearray)) and len(png) > 0)
    rep.check("the composed prompt is what the image model was asked",
              card.generated and "Seta Onix" in card.generated[0]["prompt"])
    rep.check("retrieval is told the card is back in rag mode", get_gpu_mode() == "rag")
    mp.undo()

    # ── 3. a stuck diffusion slot: the clear must reach Studio, on a LIVE client ──
    mp = MP()
    card = Card(stuck=True)
    card.install(mp)
    err3, lines3 = await logged(B.generate_image("a lantern on the mossy bridge"))
    rep.check("a load that never becomes ready is reported as ImageGenError",
              isinstance(err3, I.ImageGenError), f"{type(err3).__name__}: {err3}")
    rep.check("the stuck-slot unload is an HTTP request that actually arrives",
              card.rec.count("/unload") >= 1 and not any(
                  "stuck-state unload failed" in m for m in lines3),
              " | ".join(card.rec.paths()))
    rep.check("the load is really retried after the clear",
              card.rec.count("/load") == 2,
              f"loads: {card.rec.count('/load')}, status reads: {card.status_checks}")
    waits = [s for s in card.sleeps if s == 15]
    rep.check("exactly one 15 s wait, between the two attempts (no tail sleep)",
              len(waits) == 1, f"retry waits: {waits}")
    rep.check("…and the failed window still handed the card back to rag mode",
              card.mode == "rag" and card.rec.switches("rag") == 1)
    mp.undo()

    # ── 4. the helper's verdict is read as a verdict ──
    mp = MP()
    card = Card()
    card.install(mp)

    def verdict(method, url, payload, n):
        path = urlparse(url).path
        if path.endswith("/mode") and method == "POST":
            mode = (payload or {}).get("mode", "rag")
            if mode == "image":
                return resp({"ok": False, "mode": "rag",
                             "detail": "refused: image backend unreachable"})
            return resp({"ok": True, "mode": "rag",
                         "detail": "now rag (an earlier restore was refused; retried)"})
        return resp({"mode": card.mode})

    card.rec.router = verdict
    err, lines = await logged(B.generate_image("a lantern on the bridge"))
    rep.check("a refused switch does NOT proceed to paint",
              isinstance(err, I.ImageGenError) and not card.generated,
              f"{type(err).__name__}: {err}")
    rep.check("the refusal is not logged as a successful switch",
              not any("gpu mode -> image" in m for m in lines), f"logs: {lines}")
    rep.check("after a failed window the card is still reported as rag to retrieval",
              get_gpu_mode() == "rag", f"mode: {card.mode}")
    mp.undo()

    # a healthy restore whose prose merely MENTIONS a past refusal
    mp = MP()
    card = Card()
    card.install(mp)
    card.rec.router = verdict
    refused = None
    try:
        await B.ensure_image_mode()       # the image switch is refused -> raises
    except I.ImageGenError as e:
        refused = e
    rep.check("the refusal stops before any paint call",
              refused is not None and not card.generated, str(refused)[:70])
    logged_msgs: list[str] = []

    class Cap(logging.Handler):
        def emit(self, r: logging.LogRecord) -> None:
            logged_msgs.append(r.getMessage())

    cap = Cap()
    B.log.addHandler(cap)
    restore_err = None
    try:
        await B._switch_gpu_mode("rag")
    except Exception as e:  # noqa: BLE001 — this is the failure being reported
        restore_err = e
    finally:
        B.log.removeHandler(cap)
    rep.check("a healthy rag restore that mentions an old refusal is not a refusal",
              restore_err is None
              and not any("refused the rag restore" in m for m in logged_msgs),
              f"{type(restore_err).__name__}: {restore_err}")
    rep.check("…and its retrieval notification actually ran", get_gpu_mode() == "rag")
    mp.undo()

    # ── 5. a 200 that is not JSON is an error, not a traceback ──
    mp = MP()
    card = Card()
    card.install(mp)
    card.rec.router = lambda m, u, p, n: resp(
        None, 200, raw=b"<!doctype html><html><body>502 Bad Gateway</body></html>")
    err2 = None
    try:
        await B.generate_image("a lantern on the bridge")
    except Exception as e:  # noqa: BLE001
        err2 = e
    rep.check("an HTML body from a JSON endpoint becomes ImageGenError",
              isinstance(err2, I.ImageGenError),
              f"{type(err2).__name__}: {str(err2)[:80]}")
    rep.check("…and the card still came back to rag mode",
              card.mode == "rag" and get_gpu_mode() == "rag")
    mp.undo()

    # ── 6. a batch: one bad moment does not lose the rest, ONE window total ──
    mp = MP()
    card = Card()
    card.install(mp)
    from bot_core import session_images as SI
    chan = Chan()
    results = await SI._paint_batch(["Seta Onix at the bridge",
                                     "boom: Marvin at the table",
                                     "Romi Stachelpfote lights the fuse"], chan, "S05")
    painted = sum(1 for r in results if isinstance(r, (bytes, bytearray)))
    rep.check("3 moments, 1 transport failure, 2 delivered",
              painted == 2, f"{[type(r).__name__ for r in results]}")
    rep.check("the failure travels as its own entry (nothing aborted, nothing lost)",
              isinstance(results[1], Exception), repr(results[1])[:80])
    rep.check("the whole batch spent ONE window on the card",
              card.rec.switches("image") == 1 and card.rec.switches("rag") == 1
              and card.mode == "rag",
              " | ".join(card.rec.paths()))
    rep.check("the batch's progress message was edited per phase, then deleted",
              chan.edits >= 2 and chan.deleted == 1,
              f"edits={chan.edits} deletes={chan.deleted}")
    rep.check("rag mode is live again for chat after the batch", get_gpu_mode() == "rag")
    mp.undo()

    # ── 7. the composer's report goes back to the model that wrote the plan ──
    mp = MP()
    card = Card()
    card.install(mp)
    model = with_chat(mp, [PLAN_COLLECTIVE, PLAN_SETA])
    out = (await I.rewrite_prompt("die ganze Gruppe stellt sich Boss Frey"))[0]
    joined = "\n".join(model.users)
    rep.check("a collective subject is reported back as a finding",
              "collective_subject" in joined, joined[-120:].replace("\n", " "))
    rep.check("the SECOND plan is the one painted, not the first",
              "die ganze Gruppe" not in out and "Seta Onix" in out, out[:90])
    mp.undo()

    # ── 8. who gets chased: a named NPC yes, a rhyme no ──
    mp = MP()
    card = Card()
    card.install(mp)
    model = with_chat(mp, [PLAN_BOSS])
    await I.rewrite_prompt("Boss Frey blocks the path")
    rep.check("an NPC the request names, with no verified appearance, is chased",
              any("Search the vault for each one NOW" in u for u in model.users))
    mp.undo()

    mp = MP()
    card = Card()
    card.install(mp)
    model = with_chat(mp, [PLAN_BOSS.replace("Boss Frey blocks the path",
                                             "An embossed door stands in the keep")])
    await I.rewrite_prompt("paint the embossed door of the keep")
    rep.check("a name hiding inside an ordinary word does not buy a lookup turn",
              not any("Search the vault for each one NOW" in u for u in model.users),
              "lookups fired for 'embossed' -> Boss Frey")
    mp.undo()

    # ── 9. the lookup window: mechanics against the real lock and real mode ──
    mp = MP()
    card = Card()
    card.install(mp)
    if hasattr(I, "_LookupWindow"):
        # The public accessor is what the split added; the wait itself is older.
        accessor = getattr(B, "card_lock", None)
        rep.check("the lock a lookup waits on is reachable as a public accessor",
                  accessor is not None and accessor() is B._gen_lock,
                  "" if accessor is not None else "no public card_lock() at this shape")

        seen: dict[str, Any] = {}

        async def window_and_lookup() -> bool:
            async def hold() -> None:
                async with B._gen_lock:
                    await B.ensure_image_mode()          # real switch: rag -> image
                    seen["mode_while_held"] = get_gpu_mode()
                    await asyncio.sleep(0.3)

            t = asyncio.create_task(hold())
            await asyncio.sleep(0.08)
            async with I._LookupWindow("named with no verified appearance: Boss Frey") as w:
                seen["waited"] = w.waited
                seen["mode_at_lookup"] = get_gpu_mode()
            await t
            return w.waited

        waited = await window_and_lookup()
        rep.check("a vault lookup queued behind a live painting window",
                  waited and seen.get("mode_at_lookup") == "rag",
                  f"while held: {seen.get('mode_while_held')} / at lookup: "
                  f"{seen.get('mode_at_lookup')}")
        rep.check("the window's own rag restore is what made retrieval live again",
                  seen.get("mode_while_held") == "image" and get_gpu_mode() == "rag")

        async def self_fix() -> bool:
            async with B._gen_lock:
                await B.ensure_image_mode()
                async with I._LookupWindow("") as w:   # a fix from the model's own words
                    return w.waited

        rep.check("a fix that needs no retrieval never waits",
                  (await self_fix()) is False)
    else:
        # No lookup window at all: a lookup arriving mid-painting would have run
        # with the reranker stopped and answered from lexical-only hits.
        for n in ("the lock a lookup waits on is reachable as a public accessor",
                  "a vault lookup queued behind a live painting window",
                  "the window's own rag restore is what made retrieval live again",
                  "a fix that needs no retrieval never waits"):
            rep.check(n, None, "no _LookupWindow at this shape")
    mp.undo()

    # ── 10. the fallback ladder: no plan -> the raw request (one path, v2 step 4) ──
    mp = MP()
    card = Card()
    card.install(mp)
    model = with_chat(mp, ["not a plan at all", PROSE_ANSWER])
    out = await I.prepare_prompt("a lantern on the bridge")
    rep.check("no <image_plan> block (even after the retry) paints the RAW request",
              out == "a lantern on the bridge", out[:60])
    mp.undo()

    mp = MP()
    card = Card()
    card.install(mp)
    model = with_chat(mp, [""])
    out = await I.prepare_prompt("a lantern on the bridge")
    rep.check("a rewrite that answers nothing at all paints the RAW request",
              out == "a lantern on the bridge", out[:60])
    mp.undo()


    # ── the v2 shapes: typed scene, finding policy, frame split, the state objects ──
    mp = MP()
    card = Card()
    card.install(mp)
    two = ("<image_plan>" + chr(10) + '{"setting": {"place": "on the old arched bridge", '
           '"time": "at dusk"}, "beats": [{"who": "Seta Onix", "verb": "draws", '
           '"object": "her bow"}, {"who": "Marvin", "verb": "rolls", '
           '"object": "forward", "manner": "wheels whirring"}], '
           '"figures": [{"name": "Seta Onix", "pose": "drawing her bow"}, '
           '{"name": "Marvin", "pose": "rolling forward"}]}' + chr(10)
           + "</image_plan>")
    with_chat(mp, [two])
    out = await I.prepare_prompt("seta und marvin auf der alten brücke")
    rep.check("a typed plan's scene sentence is written by the composer",
              "On the old arched bridge, at dusk." in out,
              out.split(" Exactly ")[0][-90:])
    rep.check("the scene is not model prose (no `scene` field was given)",
              "Seta Onix draws her bow" in out and "Marvin rolls forward" in out)
    from bot_core import image_prompt as IP
    rep.check("every finding code has an owner in FINDING_POLICY",
              all(owner in ("renderer", "model", "report")
                  for owner in IP.FINDING_POLICY.values()),
              str(sorted(set(IP.FINDING_POLICY.values()))))
    frames = IP.frames_for(IP.extract_plan(two), I.prompt_profile.load().__class__(
        **{**I.prompt_profile.load().__dict__, "frame_split_at": 1}))
    rep.check("a cast past the split ceiling becomes captioned frames",
              len(frames) == 2 and [c for _p, c in frames] == ["1/2", "2/2"],
              str([c for _p, c in frames]))
    rep.check("the plan memory is an object that can be reset, not a bare dict",
              isinstance(I.PLANS, I.PlanMemory), type(I.PLANS).__name__)
    rep.check("the card window is one object with a reset() seam",
              hasattr(B, "CARD") and B.CARD.hold_started_at == 0.0,
              type(getattr(B, "CARD", None)).__name__)
    mp.undo()

    return _tail(rep)


def _tail(rep: Report) -> int:
    print(f"\n{rep.ok} checks passed, {rep.bad} failed, {rep.na} not applicable "
          f"at this shape")
    return 1 if rep.bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.exit(asyncio.run(main(args.verbose)))
