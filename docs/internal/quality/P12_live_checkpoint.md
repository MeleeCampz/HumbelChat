# P12 live checkpoint — the checks the sandbox cannot run

Prepared 2026-12-06, **not run**. Everything here needs the host: the real `data/`
vault, the real `.env`, the Docker network, and a real bot process. Run them in order;
1–4 are the ones that decide whether this package did its job.

Setup once:

```bash
cd <repo>            # the host working tree, with data/ present
git fetch && git checkout qa/p12-tests     # or refactor/quality-sweep after the merge
```

---

## 1. The suite on the tree that has the campaign vault

```bash
python -m pytest -q -p no:cacheprovider -rs 2>&1 | tail -15
```

**Expect:** `2238 passed`, **zero skipped**. If any test skips, the reason names the vault
file it wanted — that is the §A fixture talking, and on the host it should not have
anything to complain about.

**Then check the twelve vault tests really ran** (they are the reason §A exists):

```bash
python -m pytest tests/test_images.py tests/test_image_prompt.py -q -p no:cacheprovider \
    -k "profile or sheet or roster or party or policy or anchor" -v 2>&1 | tail -25
```

**Expect:** none of them `SKIPPED`. A skip here on the host means the vault moved or a
file is empty — `dir data\knowledge\humblewood` would be the next command.

## 2. Fresh clone: the skip path must be honest, not red

```bash
git clone --branch qa/p12-tests <repo-url> %TEMP%\p12-clone
cd %TEMP%\p12-clone && python -m pytest -q -p no:cacheprovider -rs 2>&1 | tail -20
```

**Expect:** `2226 passed, 12 skipped` and **zero failures**. Each skip names the file it
wanted and says `data/ is gitignored`. On the trunk tip before this package the same
command produced **11 failures** — that difference is the whole finding.

## 3. The operator's own environment must not leak into the tests

```bash
for /f "usebackq delims=" %%v in (".env") do set "%%v"     # cmd: load .env into the shell
python -m pytest -q -p no:cacheprovider 2>&1 | tail -5
```

(Or on Linux/macOS: `set -a; . ./.env; set +a; python -m pytest -q`.)

**Expect:** the same green run. Before this package this exact command produced
**37 failures + 1 error**, because `conftest` defaulted its pins and `main.py`'s
`load_dotenv()` won.

## 4. The coverage ratchet

```bash
python -m pytest -q -p no:cacheprovider --cov --cov-report=json:coverage.json
python scripts/coverage_floors.py --report coverage.json
```

**Expect:** `all package floors held.`, `P11_image_pipeline` at 93.60 % with
`bot_core/image_backend.py` at 100.0, and one named line under `measured but in NO package
floor:` — `scripts/gpu_switch_helper.py`. That line is P13's open item; it is not a
failure here. If `coverage_floors.py` prints `statements 1952 -> …`, read it as "code
moved", not as an improvement.

If a floor falls on the host but not in the sandbox, the difference is `data/`: a test
that skips changes which lines run. Record the number rather than editing the floor —
`--update --lower "why"` is the only way a floor moves down, and the reason goes in the
file.

## 5. Hermeticity against a network the sandbox does not have

The sandbox's tripwire is the promise; on the host it should be provable from the outside:

```bash
python -m pytest -q -p no:cacheprovider 2>&1 | grep -i "outside the loopback\|getaddrinfo"
```

**Expect:** nothing. If a test reaches out, the failure names the test and the host it
tried to resolve — paste that into the backlog rather than adding an exception.

Optional stronger version (host with a proxy or firewall log): run the suite and confirm
the log shows no connections from the test process at all.

## 6. Wall clock on the real machine

```bash
time python -m pytest -q -p no:cacheprovider
```

**Expect:** under a minute. The sandbox measured **57.3 s → 31.2 s** for the same command
in a clean clone, and **32.3 s** for 2238 tests with the vault present (§D–§E are the
19 seconds of that). If the host is materially slower, the first thing to check is whether a test is
retrying a real backend — `pytest --durations=15` names it.

## 7. The retry ladder is still the ladder production had

`RAG_SIDECAR_RETRY_BACKOFF_S` moved from a module constant to a setting (default 1.5 s).
Check the production behaviour, not the setting:

```bash
docker compose stop embedder-llama
docker compose up -d bot
docker compose logs bot | grep -iE "retry|backoff|circuit"
```

**Expect:** the same ladder as before this package — attempts separated by ~1.5 s, then
the circuit breaker opening with its cooldown message. Then:

```bash
docker compose start embedder-llama
```

**Expect:** the breaker closes on the next answer (a probe or an encode, either way
`remote_circuit_open()` goes False).

## 8. The shutdown drain, on a process that really shuts down

`BOT_SHUTDOWN_DRAIN_S` (5.0 s) is asserted as a value by one test and overridden to
0.3 s in the four drain tests (§D). On the host, watch the real bound:

```bash
docker compose restart bot
docker compose logs --since 2m bot | grep -iE "shutdown|drain|stranded|cancelled"
```

**Expect:** the drain finishes inside 5 s; anything still running is **named** in the log
rather than silence, and the process exits. A shutdown that hangs is the defect the bound
exists for.

## 9. The shared interaction double did not hide a command that breaks Discord's rules

§F made the doubles enforce the 2000-character limit and the already-answered state. The
live counterpart is a real oversized command:

```
/botperms
/summarize <a URL whose text is > 6000 characters>
/upload_kb <a file whose name is 120 characters>
```

**Expect:** paginated replies, each under 2000 characters, no "This message could not be
edited" red exclamation from Discord, and no `@everyone`-style ping from echoed text.

---

## What "run it" would let this package claim

Checks 1–4 are the difference between "the suite is green in the sandbox" and "the suite
is green as evidence about this repo": the vault present, the vault absent, the operator's
environment loaded, and the floors held. 7 and 8 are the two production behaviours this
package touched (`kb/embedder.py`'s ladder, the drain bound P10 added) and both are
asserted only indirectly by unit tests here.
