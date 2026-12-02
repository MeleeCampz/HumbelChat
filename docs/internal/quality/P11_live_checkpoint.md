# P11 live checkpoint — the image pipeline against the real card

Nine checks that cannot be made hermetically. They need the 4070, the gpu-switch
helper, the Studio container, a real vault sheet, and a Discord channel. Run them on
the host with the stack up (`docker compose ps`), in the channel `/image` normally
runs in.

Read-only except checks 2, 3 and 6, which change config or a vault sheet; each says
what to put back. **Check 6 edits the campaign vault** — it is a scratch section you
delete afterwards.

Before starting: `./scripts/gpu_switch.sh status` must say `rag`. If it says `image`,
a hold window is live; wait it out (`IMAGE_MODE_HOLD_S`) or run
`./scripts/gpu_switch.sh rag` first.

---

## 1. The stuck-slot unload is a request that actually arrives (P11 §A)

**Why**: the recovery from a stalled `images/load` issued `POST
/api/inference/images/unload` on a client httpx had already closed. It raised before
touching the network and the only trace was a log line saying the unload failed.

**Do**: run `/image` normally once, then make a load stall — stop Studio *while* the
load is in flight:

```bash
docker compose exec bot python -c "print()"          # warm the container
# in another shell, start a generation (/image anything), then immediately:
docker compose stop studio
```

Watch both sides:

```bash
docker compose logs -f --tail=80 studio   2>/dev/null | grep -i "unload\|load"
tail -f data/logs/bot.log | grep -Ei "unload|stuck-state|load attempt"
```

**Expect**: in the **Studio** log a `POST /api/inference/images/unload` per failed
attempt, and on the bot side **no** `stuck-state unload failed (retrying anyway)`
line. That line firing means §A is not in the running build. (If Studio is already
down you get the §D/§E shape instead — start Studio, then kill it mid-load.)

## 2. The load retry has no 15 s tail (P11 §B)

**Why**: the retry slept 15 s after the *final* failed attempt too, inside
`_gen_lock` — 15 s the 4070 was held out of rag mode with the reranker and embedder
stopped, before the restore could start.

**Do**: in a scratch `.env` for one run, shorten the knobs so the failure is cheap to
watch (`IMAGE_LOAD_TIMEOUT_S=20`, `IMAGE_WAIT_STEP_S=5`), start a load that cannot
succeed (`docker compose stop studio` first, then `/image anything`), and time the log:

```bash
tail -f data/logs/bot.log | grep -Ei "load attempt|not ready after|switch to rag"
```

**Expect**: attempt 1, a gap, attempt 2, and then **immediately** the switch back to
rag — the `switch to rag` line lands within a couple of seconds of the final
`not ready after`, not 15 s later. Restore the `.env` values afterwards.

## 3. The gpu-switch verdict is read from the contract, not from prose (P11 §C)

**Why**: `"refused" in detail` made a *healthy* rag restore whose wording mentioned an
earlier refusal look like a new refusal — the caller then skipped the
`rag mode restored` notification, so retrieval kept skipping dense retrieval while the
reranker was live.

**Do (a — the false refusal)**: make one real refusal first, then a healthy restore,
and read both lines in order:

```bash
docker compose stop studio                       # helper refuses image mode
# /image anything  -> expect "gpu-switch refused the switch to image"
./scripts/gpu_switch.sh rag
tail -f data/logs/bot.log | grep -Ei "gpu-switch|rag mode restored|switch to rag"
```

**Expect**: a refusal line for the first, and for the restore the ordinary
`gpu-switch mode -> rag` INFO line — **not** a second refusal, and the retrieval
notification runs. A `refused` line after a successful `gpu_switch.sh rag` means the
old substring check is still in the running build.

**Do (b — the degraded restore)**: with mode in `image`, stop one sidecar and restore:

```bash
./scripts/gpu_switch.sh image
docker compose stop reranker-llama       # name it from `docker compose ps`
./scripts/gpu_switch.sh rag
```

**Expect**: `gpu-switch mode -> rag … BUT health check failed …` logged at
**WARNING** (the line names `GET http://localhost:8081/health` and `check docker
logs`), and the bot still reports rag to retrieval — the card really is in rag mode.
Put the sidecar back: `docker compose up -d reranker-llama`.

## 4. A 200 that is not JSON is an image error, not "That command failed" (P11 §D)

**Why**: a proxy or a half-broken container answers `/api/inference/images/status`
with HTML. `json.JSONDecodeError` is not an `ImageGenError`, so it walked past every
handler: the single `/image` path showed the generic command-failure message, and the
highlight batch aborted the remaining moments.

**Do**: point the card at something that answers HTML, in a scratch env for one run:

```bash
# .env for this run only
IMAGE_INFER_URL=http://host.docker.internal:8888   # no /v1 -> an HTML/404 page
```

Then `/image a lantern on the table`, and separately a batch that will produce
highlights (`/end_session` on a session with recorded content).

**Expect**: the reply names the backend problem — the endpoint, the status code and a
short prefix of the body — and **not** "That command failed". In the batch case the
other moments are still attempted and the already-painted ones still arrive. Restore
`IMAGE_INFER_URL=http://host.docker.internal:8888/v1`.

## 5. One dead moment does not take the batch with it (P11 §E)

**Why**: `APIConnectionError` / `APITimeoutError` / `asyncio.TimeoutError` escaped the
per-image handler, so the remaining moments were never attempted and the images that
had already painted were lost (delivery happens after the batch returns).

**Do**: get a multi-moment highlight run (3+ moments), and kill the card between
moments:

```bash
# while the progress message says "painting (k/N)":
docker compose restart studio
tail -f data/logs/bot.log | grep -Ei "moment|batch|switch to rag"
```

**Expect**: a per-moment error line for the moment that died, the **remaining**
moments attempted anyway, the images painted before the death **delivered** in the
channel, one summary notice naming the failed count, and `switch to rag` at the end.
Old behaviour was: nothing after the failure, nothing delivered, and a bare exception
class name as the reason.

## 6. An ambiguous name comes back as a finding, once (P11 §F)

**Why**: a plan name matching two Visual Anchors chose neither, logged, and told the
model only "no verified appearance — look it up". The lookup searched the same short
name, found the same two sheets, and the loop spent a corrective turn (and possibly a
card wait) on something fixable by writing the full spelling.

**Do**: add a scratch second anchor to `Characters/Player Characters.md` whose name
shares a prefix with a real one — e.g. copy the `Colum Bidae` heading and rename it
`Colum Scratch` — then:

```bash
# /image colum at the fountain
tail -f data/logs/bot.log | grep -Ei "no anchor chosen|ambiguous"
```

**Expect**: **one** `… matches several Visual Anchors — no anchor chosen` line per
ambiguous name per composition (it used to fire up to five times for the same name),
and a `name_ambiguous` finding in the findings list — which names both sheet spellings
and asks for the full one. Delete the scratch section when done (the vault sync will
commit it, so do it in a commit you can drop, or revert it).

## 7. A name hiding inside a word does not buy a lookup turn (P11 §J)

**Why**: the lookup trigger matched name *letters* against the request text. In this
campaign "the old **column**", "a **bubonic** plague doctor" and "the **embossed**
door" named Colum Bidae, Bubo Krallensturm and Boss Frey — each one costing a
corrective turn (~52 s at `IMAGE_REASONING_EFFORT`) and, because a vault fix queues
behind the card, possibly a whole painting window.

**Do**: two `/image … --dry-run`-adjacent requests in the same channel, one on each
side of the line:

```
/image the embossed door standing alone in a torchlit hall, no characters
/image paint Boss Frey standing at the brink of the old bridge
```

Then:

```bash
tail -f data/logs/bot.log | grep -Ei "lookup|search_kb|awaiting_lookup|ungrounded"
```

**Expect**: the first request runs **no** lookup pass (no lookup tool call, no
`awaiting_lookup` phase). The second does run one if Boss Frey has no verified
appearance in the vault — that is the lookup working as designed. If the first request
triggers a vault search for "Boss", the pre-fix matcher is still running.

## 8. The rewrite still finishes before the switch, and a lookup waits for the card (unchanged, guard rail)

**Why**: the split made this a module boundary; it must stay true. A rewrite's KB tools
include the reranker, which the switch takes offline.

**Do**: two `/image` calls back to back. During the second, look at the progress
message and the log:

```bash
tail -f data/logs/bot.log | grep -Ei "mode -> image|mode -> rag|awaiting_lookup|rewrite"
```

**Expect**: for the second call, **no** `mode -> image` line (the hold kept image
mode); the rewrite phase finishes *before* any `mode -> painting`; and if a lookup
window opens mid-painting, its own `awaiting_lookup` phase appears and its rag restore
is what re-enables dense retrieval afterwards.

## 9. The composed prompt is still the composed prompt (regression guard)

**Why**: the split touched every call site that hands a prompt to the card.

**Do**: the dry-run ladder again for a 4–7 character request:

```
/image <the party at the old bridge, seven named characters> --dry
```

**Expect**: the reply is the **final** prompt (style sentence, the figure-count line,
identity-first clause order) in pieces that each fit one Discord message, with a
character-count header; the length lands in the same band the pipeline measures today
(~1900–3600 chars for 4–7 figures). Then paint it once and confirm the painted request
in `dev.log` is byte-identical to what the dry run reported.

---

## Recording

Paste the outputs into `docs/internal/quality/P11_live_checkpoint.md` under a
`## Results` heading (or into the P11 backlog entry), with the host's git
commit (`git rev-parse --short HEAD`) and `./scripts/gpu_switch.sh status` before and
after. Checks 1, 2, 4 and 5 need the card to be broken on purpose — if you would
rather not disturb the steady state, run them in the scratch container recipe used for
P5 (§Live 2) rather than against the production stack.
