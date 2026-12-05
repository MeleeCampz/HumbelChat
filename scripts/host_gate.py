#!/usr/bin/env python3
r"""Run the sweep's HOST-SIDE half in one command (quality sweep P16).

Run:  python scripts/host_gate.py                 # from the repo root, in the Windows .venv
      python scripts/host_gate.py --fast          # skip the pytest suite (everything else runs)
      python scripts/host_gate.py --json          # machine-readable results
      python scripts/host_gate.py --only logs_shutdown,helper_mode
      python scripts/host_gate.py -v              # echo every subprocess: command, exit, seconds
      python scripts/host_gate.py --emulate            # drive read-only slash commands in the container
      python scripts/host_gate.py --e2e-full           # + the WRITE tiers against a scratch KB copy
      python scripts/host_gate.py --allow-restart      # unlocks `docker compose restart bot`
      python scripts/host_gate.py --allow-helper-post  # unlocks malformed-body POSTs to the helper

ON THE HOST (Windows PowerShell, the repo's OWN interpreter — the deployment is `python:3.12-slim`):

      cd C:\Repos\GitHub_Me\HumbelChat
      .\.venv\Scripts\python.exe scripts\host_gate.py
      .\.venv\Scripts\python.exe scripts\host_gate.py --json > gate.json

The second form sends the rows to a file and the banner + wall time + tally to STDERR, so the
terminal is never blank and `gate.json` stays pure JSON. Subprocesses run at the REPO ROOT (`cwd` is
set), so `docker compose` answers about this repo's compose file whatever directory you invoked from.
A real run costs tens of seconds (mypy ~15-25 s, the suite ~40-60 s, five rehearsals ~10-20 s);
`-v` makes that visible per subprocess. A run that costs ~0 s and prints `HOLLOW RUN` measured
nothing — the usual causes are the wrong python (the Microsoft Store stub, or a global interpreter
with no mypy/ruff/pytest), Docker Desktop not running, or the stack not up. The banner names the
interpreter, the repo root and the wall time, and warns when the interpreter is not the one the
container runs on.

WHY THIS EXISTS
---------------
`refactor/quality-sweep` (14 packages, 2388 tests) was verified OFFLINE: a Linux sandbox on
Python 3.14, with doubles instead of Discord, the docker socket or a live model. Its own close-out
(`docs/internal/quality/SWEEP_REPORT.md` §6) lists the missing half: the ten
`docs/internal/quality/P*_live_checkpoint.md` files, never run, and the mypy promise never
re-checked on the 3.12 interpreter the project actually ships.

Those docs are correct but they are prose a person executes by hand. This script executes the
half that is mechanically checkable, in one table, and says plainly which half it cannot do. A
host-side agent (or you) runs one command and gets an answer instead of a checklist.

WHAT IT CHECKS (and what it REFUSES to do)
------------------------------------------
Local, in the host venv: the type gate, ruff, the pytest suite, and the five offline rehearsals —
those last ones are the reason this script exists: P15 §1 found a rehearsal that had been reading
a setting nothing read for eleven packages, because no gate re-ran the rehearsals.
Services: `docker compose ps`, the gpu-switch helper's `GET /mode`, the rag-mode sidecars, Studio.
Logs: the four §B observability lines on a healthy system, the §B5 shutdown line, the §E4
contextual-fill counts, the §E1 legacy-anchor announcement, the §A import-shape greps, the §E6
payload greps, and a traceback sweep.
In the container: `bot_core.perms_report.CHECKS` against the container's own `discord.Permissions`,
and the legacy-anchor split shape against the real vault.

By DEFAULT NOTHING MUTATES. Only GET requests and the read-only docker verbs (`ps`, `logs`,
`exec`, `config`) are used; the card is never switched, no container is restarted or rebuilt, and
nothing writes outside a scratch temp dir. `--allow-restart` and `--allow-helper-post` are the two
doors that open on purpose, and a check that needs one says so and SKIPs rather than reaching.

WHAT IT CANNOT DO — read this before you call a green run "the checkpoints passed"
----------------------------------------------------------------------------------
Five of the sweep's live checks are about what a HUMAN SEES in Discord: whether a fence survives
the channel, whether a long report actually arrives, whether an ephemeral reply is visible only to
its author, whether the "is typing…" indicator is visible, whether a recap landed in the right
thread. Those are printed at the end of every run under NEEDS A PERSON, with the doc section each
one lives in. A run with zero FAIL and 12 SKIP is not a pass — it is a run that could not reach
your machine.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: The rehearsals the sweep left behind (P5 §rehearsal, P6, P8, P10, P11). P15 §1 is the reason
#: they are in a gate rather than in a docs sentence: a rehearsal that measures the wrong knob is
#: a green check that answers nothing, and no package gate re-ran them.
REHEARSALS = (
    "scripts/qa_p5_session_rehearsal.py",
    "scripts/qa_p6_kb_index_rehearsal.py",
    "scripts/qa_p8_items_rehearsal.py",
    "scripts/qa_p10_main_rehearsal.py",
    "scripts/qa_p11_image_rehearsal.py",
)

#: `scripts/type_gate.py`'s NO_TOOL_EXIT (P17 §1): "there is no mypy in this interpreter", which is a
#: different report from "there are N errors" and has to reach the console as a SKIP with a reason.
#: The first host run (2026-12-02) printed "1 error(s)" for a bare `No module named mypy`.
TYPE_GATE_NO_TOOL = 4

#: The four log lines §B added (P14_cross_cutting §B2/§B3/§B4/§B6). On a healthy machine none of
#: them appear; an appearance is information about THIS machine's index, which is the point.
QUIET_LINES_B: tuple[str, ...] = (
    "unreadable embedding blob",            # kb/index.py — a cache chunk whose blob cannot be read
    "could not re-chunk the file",          # kb/index.py — _rechunk() crashed during validation
    "numpy ranking failed",                 # kb/vector_db.py — ranking fell back mid-query
    "typing indicator send failed",         # utils/typing_loop.py (DEBUG level only)
)

#: P14 §A's guarantee is about module-level imports; these greps catch the case where a deferred
#: cycle is made module-level: the tree imports, then a name is missing at call time.
IMPORT_SHAPE_LINES: tuple[str, ...] = ("cannot import name", "partially initialized", "circular")

#: P11 §E6 / P14 §9: a 200 with an empty payload used to escape as a TypeError, which is not in
#: _generate_one's except list — so the user watched the bot break instead of "the paint failed".
IMAGE_PAYLOAD_LINES: tuple[str, ...] = ("not subscriptable", "NoneType")

#: P14 §B5. The failure branch used to be `except Exception: pass` INSIDE close_client(), which
#: made main.py's own handler unreachable: the clean-shutdown sequence printed either way.
SHUTDOWN_FAIL_LINES: tuple[str, ...] = (
    "Closing the shared embeddings client failed",
)
SHUTDOWN_OK_LINES: tuple[str, ...] = ("Bot shutdown complete",)

# Read-only docker verbs. A check that wants anything else needs the matching --allow-* flag, and
# `Gate.run` refuses the command rather than letting a check "just try" a mutation.
READ_ONLY_DOCKER = ("ps", "logs", "exec", "config", "version")
MUTATING_DOCKER = ("up", "down", "restart", "stop", "start", "build", "rm", "cp")

#: What the gate cannot answer from a terminal. Each row is (label, where the steps live) — taken
#: from the checkpoint docs, not invented, so the list is a pointer and not a summary.
NEEDS_A_PERSON: tuple[tuple[str, str], ...] = (
    ("/end_session refused the second call while the first was still running",
     "P5_live_checkpoint.md §1"),
    ("a fence, a heading and a long table render correctly in the channel",
     "P3_live_checkpoint.md §2–§4, P1_utils findings §2/§4"),
    ("the /ocr 1901–1971 character band arrives with its header",
     "P3_live_checkpoint.md §3"),
    ("/reindex_kb and /sync_kb long reports actually get delivered",
     "P3_live_checkpoint.md §4, P9_live_checkpoint.md"),
    ("an ephemeral reply is visible only to its author; a recap lands in the right thread",
     "P9_live_checkpoint.md, P3_live_checkpoint.md §1"),
    ("the 'is typing…' indicator stays visible through a long AI wait",
     "P1_utils findings §7 (utils/typing_loop.py)"),
    ("/image paints, the card switches and comes back, and the composed prompt is the composed prompt",
     "P11_live_checkpoint.md §1–§9, P14_live_checkpoint.md §9"),
    ("/perms names no permission as 'unknown' that its own intents obviously settle",
     "P14_live_checkpoint.md §8"),
    ("a malformed reminder in the store is reported, not poison",
     "P5_live_checkpoint.md §6"),
)


@dataclass
class Result:
    name: str
    status: str          # PASS | FAIL | SKIP | INFO
    detail: str = ""
    doc: str = ""
    secs: float = 0.0    # measured, so a run that did nothing is VISIBLE as data

    def line(self, *, timing: bool = False) -> str:
        out = f"  {self.status:5}  {self.name}"
        if self.detail:
            out += f"  — {self.detail}"
        if self.doc:
            out += f"   [{self.doc}]"
        if timing and self.secs:
            out += f" ({self.secs:.1f}s)"
        return out


#: The slash-command surface the in-container emulator drives is the tiered table in
#: ``scripts/e2e_scenarios.py`` (one place, so a command added without a scenario fails the
#: suite). `--emulate` runs the read-only `safe` tier; `--allow-chat` adds `chat,image` (which
#: includes a **dry** `/generate_image` — the rewrite runs and nothing is painted). The
#: `mutating`, `heavy` and `paint` tiers are never run here: they write state or own the 4070.
EMULATE_DEFAULT_TIERS = "safe"
EMULATE_CHAT_TIERS = "safe,chat,image"


def _child_env() -> dict[str, str]:
    """The environment every subprocess the gate runs inherits.

    `PYTHONIOENCODING`/`PYTHONUTF8` make the python children — pytest, the rehearsals, the type gate —
    write UTF-8 instead of the console's legacy code page. On the host on 2026-12-03 they did not, and
    the gate spent a whole run collecting text it then could not print (see `_emit`)."""
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def _emit(stream: Any, text: str) -> None:
    """Print a line on a console that may not be able to encode it.

    The host's console is cp1252. The host run of 2026-12-03 finished EVERY check and then died in
    `print(r.line(timing=True))`:

        UnicodeEncodeError: 'charmap' codec can\'t encode character \'\\ufffd\' in position 346

    The U+FFFD had come in through the gate\'s own decoding of a rehearsal\'s cp1252 output, so it
    measured the machine and could not report it. Two fixes, one on each side: decode undecodable
    bytes as escapes instead of replacement characters, and let the write fall back to the stream\'s own
    encoding. A row that arrives as `\\udcff` is ugly and still a measurement; a traceback at the print
    is not."""
    try:
        stream.write(text + "\n")
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        data = (text + "\n").encode(enc, "backslashreplace")
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            buffer.write(data)
        else:  # pragma: no cover - a stream with no buffer and a strict encoding
            stream.write(data.decode(enc, "backslashreplace"))


@dataclass
class Options:
    suite: bool = True
    emulate: bool = False
    allow_chat: bool = False
    verbose: bool = False
    allow_restart: bool = False
    allow_helper_post: bool = False
    log_since: str = "30m"
    #: Known-benign traceback fragments a repo owner can add with --expect-traceback, so a real
    #: but understood line does not turn the gate red forever (and never silently).
    expected_tracebacks: tuple[str, ...] = ()
    #: How long the suite may run before the gate calls it a hang. The sandbox runs 2 575 tests in
    #: 40 s; the host run of 2026-12-03 parked for 45 minutes printing nothing, because `--json`
    #: buffers until the end and `-p no:cacheprovider` leaves nothing to watch. Long enough for a slow
    #: machine, and a knob, so the wait is a decision rather than a surprise.
    suite_timeout: int = 3600
    #: `scripts/e2e_full.py`: the WHOLE surface including the tiers that write state, isolated
    #: against a scratch copy of the KB (see that script). Opt-in like --emulate — it spends real
    #: inferences in the chat tier and, with `all`, several minutes re-embedding in the heavy tier.
    e2e_full: bool = False
    e2e_tiers: str = "safe,chat,image,mutating"


class Gate:
    """The seam every check goes through, so tests can drive each check with fixtures."""

    def __init__(self, opts: Options | None = None, *, root: pathlib.Path | None = None) -> None:
        self.opts = opts or Options()
        self.root = root or ROOT
        self.env = read_env_file(self.root / ".env")
        self._rows: list[dict[str, str]] | None = None   # `compose ps`, parsed once per run
        self.ps_exit: int | None = None
        self.ps_error: str = ""

    # ── process seam ──────────────────────────────────────────────────────────
    def run(self, argv: Sequence[str], *, timeout: int = 600) -> tuple[int, str, str]:
        cmd = list(argv)
        _refuse_mutating_docker(cmd, self.opts)
        try:
            started = time.perf_counter()
            proc = subprocess.run(
                cmd, cwd=str(self.root), capture_output=True, text=True, timeout=timeout,
                encoding="utf-8", errors="backslashreplace",
                env=_child_env(),
            )
        except FileNotFoundError as exc:
            self._trace(cmd, 127, started)
            return 127, "", f"command not found: {exc}"
        except subprocess.TimeoutExpired:
            return 124, "", f"timed out after {timeout}s: {' '.join(cmd)}"
        self._trace(cmd, proc.returncode, started)
        return proc.returncode, proc.stdout or "", proc.stderr or ""

    def _trace(self, cmd: Sequence[str], rc: int, started: float) -> None:
        """--verbose: every subprocess the gate ran, with its exit code and cost. The answer to
        "that finished instantly, did it do ANYTHING?" — a real host run is dozens of seconds."""
        if self.opts.verbose:
            print(f"    $ {' '.join(cmd)}  ->  exit {rc} in {time.perf_counter() - started:.1f}s",
                  file=sys.stderr, flush=True)

    def python_probe(self, source: str, *, timeout: int = 120) -> tuple[int, str, str]:
        """Run a snippet in THIS interpreter (the host venv), against the repo root."""
        return self.run([sys.executable, "-c", source], timeout=timeout)

    def container_probe(self, source: str, *, timeout: int = 180) -> tuple[int, str, str]:
        """Run a snippet in the running bot container — production deps, production data."""
        return self.run(["docker", "compose", "exec", "-T", "bot", "python", "-c", source],
                        timeout=timeout)

    def compose_logs(self, service: str = "bot") -> str:
        rc, out, err = self.run(["docker", "compose", "logs", "--no-log-prefix", service,
                                 "--since", self.opts.log_since], timeout=180)
        if rc != 0:
            return ""
        return out + err

    # ── http seam ─────────────────────────────────────────────────────────────
    def http(self, url: str, *, method: str = "GET", body: bytes | None = None,
             headers: dict[str, str] | None = None,
             timeout: int = 12) -> tuple[int | None, str, str]:
        if method != "GET" and not self.opts.allow_helper_post:
            return None, "", f"refused: {method} {url} needs --allow-helper-post"
        req = urllib.request.Request(url, data=body, method=method)
        if body is not None:
            req.add_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            if v:
                req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(resp.status), resp.read().decode("utf-8", "replace"), ""
        except urllib.error.HTTPError as exc:      # a 400 with a body is the ANSWER we want
            return exc.code, exc.read().decode("utf-8", "replace"), ""
        except Exception as exc:                    # noqa: BLE001 — a gate must not die on a socket
            return None, "", f"{type(exc).__name__}: {exc}"

    # ── config seams (both read the repo, never the runtime) ──────────────────
    def compose_rows(self) -> list[dict[str, str]]:
        """What `docker compose ps` reports, parsed ONCE per run (cached).

        An empty list is a fact with two meanings and the gate says which one it decided: on the host
        it means the stack is down; in a sandbox it means the daemon is not the host's. Either way the
        checks that ask a RUNNING service (the helper, the container probes) SKIP with that reason
        instead of reporting a service outage that is not happening.
        """
        if self._rows is None:
            rc, out, err = self.run(["docker", "compose", "ps", "--all", "--format", "json"],
                                    timeout=120)
            self.ps_exit = rc
            self.ps_error = err.strip()[:200]
            self._rows = parse_compose_ps(out)
        return self._rows

    def helper_url(self) -> str:
        port = self.env.get("HOST_GPU_SWITCH_PORT", "8082")
        return f"http://127.0.0.1:{port}/mode"

    def studio_url(self) -> str:
        url = self.env.get("IMAGE_INFER_URL", "")
        return url.rstrip("/") + "/models" if url else ""


# ───────────────────────────── pure readers ─────────────────────────────

def read_env_file(path: pathlib.Path) -> dict[str, str]:
    """Parse the KEY=VALUE lines of a .env file. No dotenv import, no side effects, no validation."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="backslashreplace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


VAR_REF = re.compile(r"\$\{([A-Za-z0-9_]+)(?::-([^}]*))?\}")


def expand_compose_vars(value: str, env: dict[str, str]) -> str:
    r"""`${HOST_GPU_SWITCH_PORT:-8082}` is compose syntax, not a literal port."""
    def sub(m: re.Match[str]) -> str:
        return env.get(m.group(1), m.group(2) or "")
    return VAR_REF.sub(sub, value)


def host_port_of(mapping: str) -> str:
    """`[host_ip:]host_port:container_port` -> the host port, which is the second from the end
    in BOTH shapes (`127.0.0.1:8090:8080` and `8082:8080`)."""
    parts = [p for p in mapping.split(":") if p]
    return parts[-2] if len(parts) >= 2 else ""


def compose_publish_map(text: str) -> dict[str, list[str]]:
    """service -> published host ports, read out of docker-compose.yml as text.

    Deliberately a regex over the file rather than a YAML parse: the gate must run on a host that
    has Docker and not necessarily PyYAML, and P13 §D already pins the compose/env contract with
    the same technique.
    """
    out: dict[str, list[str]] = {}
    service = ""
    for raw in text.splitlines():
        top = re.match(r"^  ([a-zA-Z0-9_.-]+):\s*$", raw)
        if top:
            service = top.group(1)
            continue
        pub = re.match(r'^\s*-\s*"?\[?([^"\s]+)\]?"?\s*$', raw)
        if pub and service and ":" in pub.group(1):
            out.setdefault(service, []).append(pub.group(1))
    return out


def parse_compose_ps(text: str) -> list[dict[str, str]]:
    """`docker compose ps --format json` rows -> [{name, state, health}], tolerant of both shapes."""
    rows: list[dict[str, str]] = []
    stripped = text.strip()
    if not stripped:
        return rows
    # Newer compose prints a JSON array, older one JSON-lines.
    try:
        loaded: Any = json.loads(stripped)
        if isinstance(loaded, dict):
            loaded = [loaded]
        for item in loaded if isinstance(loaded, list) else []:
            if isinstance(item, dict):
                rows.append(_ps_row({str(k).lower(): str(v) for k, v in item.items()}))
        return rows
    except json.JSONDecodeError:
        pass
    for line in stripped.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(_ps_row({str(k).lower(): str(v) for k, v in item.items()}))
    return rows


def _ps_row(item: dict[str, str]) -> dict[str, str]:
    state = item.get("state") or item.get("status") or ""
    labels = item.get("labels") or ""
    return {
        "name": item.get("name") or item.get("service") or "",
        "state": state,
        "health": item.get("health") or _health_label(labels) or state,
    }


def _health_label(labels: str) -> str:
    m = re.search(r"compose\.service\.health=(\w+)", labels)
    return m.group(1) if m else ""


def parse_fill_lines(text: str) -> list[dict[str, int]]:
    """The §E4 shape, in order of appearance.

    `Contextual fill round: 12 line(s) generated, 34 chunk(s) vector-repaired; 210 lagging left;
     coverage now 5734/5944.`
    """
    out: list[dict[str, int]] = []
    pat = re.compile(
        r"Contextual fill round:\s*(?P<lines>\d+)\s*line\(s\) generated,\s*"
        r"(?P<repaired>\d+)\s*chunk\(s\) vector-repaired;\s*(?P<lagging>\d+)\s*lagging left;\s*"
        r"coverage now\s+(?P<now>\d+)/(?P<total>\d+)"
    )
    for m in pat.finditer(text):
        out.append({k: int(v) for k, v in m.groupdict().items()})
    return out


def judge_fill(windows: Sequence[dict[str, int]]) -> tuple[str, str]:
    """(status, detail) for the §E4 check — 'the await not awaited' is what it is looking for."""
    if not windows:
        return "SKIP", "no `Contextual fill round` window in the log window yet (start the bot and wait)"
    last = windows[-1]
    if len(windows) < 2:
        return "INFO", f"1 window: lagging {last['lagging']}, coverage {last['now']}/{last['total']}"
    prev = windows[-2]
    if last["repaired"] > 0 and last["lagging"] == prev["lagging"] and last["now"] == prev["now"]:
        return "FAIL", (f"round reported {last['repaired']} chunk(s) vector-repaired and NOTHING moved "
                        f"(lagging {prev['lagging']} -> {last['lagging']}) — the §E4 shape: an async "
                        "repair that is awaited but leaves the cache on the pre-context vectors")
    if last["lagging"] <= prev["lagging"] and last["now"] >= prev["now"]:
        return "PASS", (f"{len(windows)} windows, lagging {prev['lagging']} -> {last['lagging']}, "
                        f"coverage {prev['now']} -> {last['now']}/{last['total']}")
    return "INFO", (f"lagging {prev['lagging']} -> {last['lagging']} (not monotone — a source file "
                    "changed between rounds is a legitimate reason)")


def parse_anchor_probe(text: str) -> tuple[int | None, int | None, list[tuple[str, int]]]:
    """Parse the §E1 probe's own output: `anchors: 9 | legacy (single-paragraph): 1` plus one
    `  Name: 7 clause(s); negated: …` line per legacy anchor."""
    head = re.search(r"anchors:\s*(\d+)\s*\|\s*legacy \(single-paragraph\):\s*(\d+)", text)
    n_anchors = int(head.group(1)) if head else None
    n_legacy = int(head.group(2)) if head else None
    per_name: list[tuple[str, int]] = []
    for m in re.finditer(r"^\s+([^:\n]{1,60}):\s*(\d+)\s*clause\(s\)", text, re.M):
        per_name.append((m.group(1).strip(), int(m.group(2))))
    return n_anchors, n_legacy, per_name


def scan_lines(text: str, needles: Iterable[str]) -> list[str]:
    low = text.lower()
    hits: list[str] = []
    for needle in needles:
        idx = 0
        while True:
            i = low.find(needle.lower(), idx)
            if i < 0:
                break
            start = low.rfind("\n", 0, i) + 1
            end = low.find("\n", i)
            hits.append(text[start:end if end >= 0 else len(text)].strip())
            idx = i + len(needle)
    return hits


def _refuse_mutating_docker(cmd: Sequence[str], opts: Options) -> None:
    """A check cannot mutate the stack "by accident": the refusal lives here, not in each check."""
    if len(cmd) < 2 or cmd[0] != "docker" or cmd[1] != "compose":
        return
    verb = cmd[2] if len(cmd) > 2 else ""
    if verb in READ_ONLY_DOCKER:
        return
    if verb in MUTATING_DOCKER:
        allowed = opts.allow_restart and verb in ("restart", "up", "start")
        if allowed:
            return
        raise PermissionError(
            f"`docker compose {verb}` is a mutation and this run did not allow it "
            "(--allow-restart unlocks restart/up/start only)")


# ───────────────────────────── the checks ─────────────────────────────

@dataclass
class Check:
    name: str
    doc: str
    fn: Callable[[Gate], Result]
    needs: str = ""      # what has to be unlocked for this check to be possible at all


DEV_TOOLS = ("mypy", "pytest", "ruff")
"""`pyproject.toml [project.optional-dependencies].dev` — the pinned trio the static half of this gate
runs on. `requirements.txt` carries the RUNTIME set only, which is how the host's first run came to
report three static results from an interpreter that had none of them (P17 §1/§2)."""


def check_dev_tools(g: Gate, probe=None) -> Result:  # noqa: ANN001 - seam for the hermetic tests
    """Say up front whether this interpreter can run the static checks at all.

    Without it, a missing mypy reaches the reader as `type_gate FAIL`, a missing pytest as
    `suite FAIL — 0 passed` and a missing ruff as a SKIP three lines apart, and nothing connects them.
    """
    import importlib.util

    find = probe or importlib.util.find_spec
    missing = [m for m in DEV_TOOLS if find(m) is None]
    if missing:
        return Result("dev_tools", "SKIP",
                      f"{', '.join(missing)} not importable in this interpreter — the sweep's static "
                      f"gates run on `pip install -e .[dev]` (mypy==2.3.1, pytest==9.1.1, "
                      f"ruff==0.16.8); requirements.txt installs the runtime set only",
                      "P17 §1/§2")
    return Result("dev_tools", "PASS", "mypy, pytest and ruff all importable here", "P17 §1/§2")


def check_type_gate(g: Gate) -> Result:
    rc, out, err = g.run([sys.executable, str(ROOT / "scripts" / "type_gate.py")], timeout=900)
    text = out + err
    # A missing mypy is a boundary, not a finding. scripts/type_gate.py used to report it as
    # "verdict: 1 error(s)" — mypy's exit status, not a count — which is the number this gate then
    # printed on the host on 2026-12-02 for an interpreter that had no mypy in it at all (P17 §1).
    if rc == 127 or rc == TYPE_GATE_NO_TOOL or "No module named mypy" in text:
        return Result("type_gate", "SKIP",
                      "mypy is not installed in this interpreter — `pip install -e .[dev]` "
                      "(mypy==2.3.1). A missing tool is not a type error.",
                      "P14_live_checkpoint §1")
    lines = [l for l in text.strip().splitlines() if l.strip()]
    # The wrapper's verdict line is the truthful instrument (it counts mypy's own summary); mypy's
    # summary line is the fallback for a bare invocation.
    verdict = next((l for l in reversed(lines) if l.startswith("verdict:")), "")
    summary = verdict or next((l for l in reversed(lines)
                               if "no issues found" in l or re.search(r"Found \d+ error", l)),
                              lines[-1] if lines else "")
    if rc == 0:
        return Result("type_gate", "PASS", summary, "P14_live_checkpoint §1")
    return Result("type_gate", "FAIL", summary or f"exit {rc}", "P14_live_checkpoint §1")


def check_lint(g: Gate) -> Result:
    rc, out, err = g.run([sys.executable, "-m", "ruff", "check", "."], timeout=300)
    if rc == 127 or "No module named ruff" in (err + out):
        return Result("lint", "SKIP", "ruff is not installed in this interpreter — "
                                      "`pip install -e .[dev]` (ruff==0.16.8)", "sweep gate")
    lines = (out or err).strip().splitlines()
    detail = lines[-1] if lines else f"exit {rc}"
    return Result("lint", "PASS" if rc == 0 else "FAIL", detail, "sweep gate")


def check_suite(g: Gate) -> Result:
    rc, out, err = g.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                         timeout=g.opts.suite_timeout)
    text = out + err
    # Same shape as type_gate: this interpreter has no pytest. Reported as "0 passed / FAIL" on the
    # host on 2026-12-02, which reads like a broken suite and is a missing dependency (P17 §2).
    if rc == 127 or "No module named pytest" in text:
        return Result("suite", "SKIP", "pytest is not installed in this interpreter — "
                                       "`pip install -e .[dev]`. A missing tool is not a failed suite.",
                      "00_baseline.md gate block")
    counts = re.search(r"(\d+) passed", text)
    skipped = re.search(r"(\d+) skipped", text)
    failed = re.search(r"(\d+) failed", text)
    if counts is None and failed is None:
        # Nothing reported a count: say what it actually printed instead of inventing "0 passed".
        return Result("suite", "FAIL", f"exit {rc}: {_tail_lines(text, 2) or 'no output'}",
                      "00_baseline.md gate block")
    detail = f"{counts.group(1) if counts else 0} passed"
    detail += f", {skipped.group(1)} skipped" if skipped else ""
    if failed:
        detail += f", {failed.group(1)} FAILED"
    return Result("suite", "PASS" if rc == 0 else "FAIL", detail, "00_baseline.md gate block")


def _tail_lines(text: str, n: int = 2) -> str:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return " | ".join(lines[-n:])


def check_rehearsals(g: Gate) -> Result:
    """The gate P15 §1 proved was missing: rehearsals re-run, not remembered.

    A non-zero exit used to be the whole report ("scripts/qa_p5_session_rehearsal.py: exit 1"), which
    is how five FAILs reached the host's reader with no cause attached. Each failure now carries the
    reason the script gave — its `FAILED:` line, or the last thing it printed (a traceback's final
    line is the finding)."""
    rows: list[str] = []
    bad: list[str] = []
    for rel in REHEARSALS:
        rc, out, err = g.run([sys.executable, rel], timeout=900)
        text = out + err
        tally = re.search(r"(\d+)/(\d+) checks passed", text)
        if rc != 0:
            failed = re.findall(r"FAILED:\s*(.+)", text)
            if "No module named" in text and not failed:
                why = (f"this interpreter cannot import the project's own dependencies "
                       f"({_tail_lines(text, 1)}) — run the gate inside the repo's .venv")
            else:
                why = failed[0][:70] if failed else (_tail_lines(text, 2) or "no output")
            bad.append(f"{rel}: exit {rc} — {why}")
            rows.append(f"{rel.split('/')[-1]} exit {rc}")
        else:
            rows.append(f"{rel.split('/')[-1]} {tally.group(0) if tally else 'exit 0'}")
    if bad:
        return Result("rehearsals", "FAIL", "; ".join(bad), "P15 §1 (close-out finding)")
    return Result("rehearsals", "PASS", "; ".join(rows), "P15 §1 (close-out finding)")


def check_compose_services(g: Gate) -> Result:
    rows = g.compose_rows()
    if g.ps_exit == 127:
        return Result("compose_services", "SKIP", "docker is not on PATH here (run this ON the host)",
                      "P14_live_checkpoint §2")
    if not rows:
        why = "no containers reported"
        if g.ps_error:
            why += f" — `docker compose ps` exited {g.ps_exit}: {g.ps_error}"
        return Result("compose_services", "SKIP",
                      f"{why} (is the stack up, or is this the sandbox daemon?)",
                      "P14_live_checkpoint §2")
    want = {"humbelchat-bot": "bot", "humbelchat-gpu-switch": "gpu-switch"}
    seen = {r["name"]: r for r in rows if r["name"]}
    missing = [n for n in want if n not in seen]
    unhealthy = [f"{n}={seen[n].get('health') or seen[n].get('state')}" for n in want
                 if n in seen and (seen[n].get("health") or "").lower() in ("unhealthy", "dead")
                 or n in seen and "running" not in (seen[n].get("state") or "").lower()]
    rag = sorted(n for n in seen if "reranker-llama" in n or "embedder-llama" in n)
    detail = f"{len(seen)} container(s); rag-mode sidecars: {rag or 'none (image mode?)'}"
    if missing:
        return Result("compose_services", "FAIL", f"not present: {missing} — {detail}",
                      "P14_live_checkpoint §2")
    if unhealthy:
        return Result("compose_services", "INFO", f"{detail}; unhealthy: {unhealthy} "
                        "(unhealthy MID-SWITCH is cosmetic — see the compose healthcheck comment)",
                      "P14_live_checkpoint §2")
    return Result("compose_services", "PASS", detail, "P14_live_checkpoint §2")


def _helper_json(g: Gate) -> dict[str, Any] | None:
    status, body, err = g.http(g.helper_url())
    if status is None:
        return None
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def check_helper_mode(g: Gate) -> Result:
    if not g.compose_rows():
        return Result("helper_mode", "SKIP",
                      "no compose stack is visible from here, so the helper's silence is a boundary "
                      "(sandbox daemon, or the stack is not up), not an outage. On the host, with the "
                      "stack up, this same check goes red when the helper is down",
                      "P13_live_checkpoint §3")
    data = _helper_json(g)
    if data is None:
        status, _body, err = g.http(g.helper_url())
        why = f"no JSON answer from {g.helper_url()}"
        if status is None:
            why += f" ({err})"
        return Result("helper_mode", "FAIL", f"{why} — the bot degrades to manual GPU mode without it",
                      "P14_live_checkpoint §2")
    mode = str(data.get("mode", ""))
    rag = data.get("rag") if isinstance(data.get("rag"), dict) else {}
    docker_ok = data.get("docker_ok")
    parts = [f"mode={mode or '?'}", f"reranker={rag.get('reranker_running')}",
             f"embedder={rag.get('embedder_running')}", f"image_loaded={data.get('image_loaded')}",
             f"docker_ok={docker_ok}"]
    if docker_ok is False:
        return Result("helper_mode", "FAIL", "docker_ok=false — " + "; ".join(parts)
                      + " (P13 §B6: check the /var/run/docker.sock mount before reading anything else)",
                      "P14_live_checkpoint §2")
    # The helper publishes its OWN verdict on the image backend (`image_status_error`, in its
    # payload since the GPU-split helper was written) and until 2026-12-05 nothing read it: on
    # that host the helper's Studio probe failed, it refused every image switch, and this row
    # still printed PASS because mode=rag looked healthy — the card IS in rag mode; it simply
    # cannot ever leave it. A check about the switcher has to read the switcher's own verdict.
    if data.get("image_status_error"):
        return Result("helper_mode", "FAIL", "; ".join(parts)
                      + " — the helper cannot read Studio's status, so it REFUSES the image switch and "
                        "/image cannot paint. Check the image backend from INSIDE the bot container "
                        "(`studio` does exactly that); a port published by another service is the "
                        "usual cause",
                      "AGENTS.md image backend")
    if mode not in ("rag", "image"):
        return Result("helper_mode", "FAIL", f"mode={mode!r} is neither rag nor image — " + "; ".join(parts),
                      "P14_live_checkpoint §2")
    if mode == "image":
        return Result("helper_mode", "INFO", "card is in IMAGE mode (a live /image window?): "
                      + "; ".join(parts) + " — rag-mode sidecars are stopped on purpose",
                      "P14_live_checkpoint §2")
    return Result("helper_mode", "PASS", "; ".join(parts), "P14_live_checkpoint §2")


def check_rag_sidecars(g: Gate) -> Result:
    data = _helper_json(g)
    if data is None:
        # The card's mode is the helper's answer. Without it this check cannot know whether the
        # sidecars SHOULD be up, and a second FAIL on top of helper_mode's is noise.
        return Result("rag_sidecars", "SKIP", "the helper did not answer, so the card mode is unknown "
                      "(helper_mode already reports that)", "AGENTS.md GPU split")
    mode = str(data.get("mode", ""))
    if mode == "image":
        return Result("rag_sidecars", "SKIP", "the card is in image mode: llama.cpp reranker and embedder "
                      "are STOPPED BY DESIGN (AGENTS.md: one mode at a time)", "AGENTS.md GPU split")
    compose = g.root / "docker-compose.yml"
    ports = compose_publish_map(compose.read_text(encoding="utf-8", errors="backslashreplace")) if compose.is_file() else {}
    wanted = {svc: ports.get(svc, []) for svc in ("reranker-llama", "embedder-llama")}
    rows: list[str] = []
    down: list[str] = []
    for svc, published in wanted.items():
        if not published:
            return Result("rag_sidecars", "SKIP", f"{svc} publishes no host port in "
                          "docker-compose.yml — the bot reaches it over the compose network only",
                          "AGENTS.md GPU split")
        host_port = host_port_of(expand_compose_vars(published[0], g.env))
        status, _body, err = g.http(f"http://127.0.0.1:{host_port}/health")
        if status is not None and 200 <= status < 300:
            rows.append(f"{svc}:{host_port} up")
        else:
            down.append(f"{svc}:{host_port} ({err or f'HTTP {status}'})")
    if down:
        return Result("rag_sidecars", "FAIL", "mode says rag but these do not answer: " + "; ".join(down)
                      + " — retrieval fails open to pre-rerank order, so the bot LOOKS healthy",
                      "P14_live_checkpoint §2")
    return Result("rag_sidecars", "PASS", "; ".join(rows), "P14_live_checkpoint §2")


def _studio_key(env: dict[str, str]) -> str:
    """The key the bot's own image calls send, in the order `config/settings.py` reads them:
    `IMAGE_INFER_API_KEY`, falling back to `INFER_API_KEY`. Empty string when neither is set — which
    is what a 401 from Studio usually means."""
    return env.get("IMAGE_INFER_API_KEY") or env.get("INFER_API_KEY") or ""


#: The Studio probe, run INSIDE the bot container — the network namespace that actually paints.
#: Measured 2026-12-05: the host's `host.docker.internal:8888` reached STUDIO while the SAME url from
#: the bot container reached a SearXNG container that had published the host port 8888 first. The
#: gate's studio check ran on the host, PASSed, and image generation was broken for every request
#: the bot made. A reachability probe has to run on the side of Docker's NAT that does the work.
_STUDIO_PROBE = r'''
import json, os, urllib.error, urllib.request

base = (os.environ.get("IMAGE_INFER_URL") or "").rstrip("/")
root = base[:-3] if base.endswith("/v1") else base
key = os.environ.get("IMAGE_INFER_API_KEY") or os.environ.get("INFER_API_KEY") or ""
print("STUDIO_PROBE base", base or "(unset)", "key_present", bool(key))
if base:
    for path, url in (("models", base + "/models"),
                      ("image_status", root + "/api/inference/images/status")):
        req = urllib.request.Request(url)
        if key:
            req.add_header("Authorization", "Bearer " + key)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                body = r.read(4000).decode("utf-8", "replace")
                print("STUDIO_PROBE", path, r.status,
                      (r.headers.get("content-type") or "-").split(";")[0],
                      body[:300].replace("\n", " "))
        except urllib.error.HTTPError as e:
            body = e.read(300).decode("utf-8", "replace").replace("\n", " ")
            print("STUDIO_PROBE", path, e.code, "body", body)
        except Exception as e:
            print("STUDIO_PROBE", path, "ERR", type(e).__name__, str(e)[:160])
'''


def parse_studio_probe(text: str) -> dict[str, Any]:
    """The container probe's own lines -> {base, key_present, models, status}.

    Each `/path` answer is {code:int|None, ctype:str, body:str, error:str}. Pure, so the judge
    below is testable without a network.
    """
    out: dict[str, Any] = {"base": "", "key_present": False, "models": None, "status": None}
    for line in (text or "").splitlines():
        parts = line.split(None, 5)
        if len(parts) < 3 or parts[0] != "STUDIO_PROBE":
            continue
        if parts[1] == "base":
            out["base"] = "" if parts[2] == "(unset)" else parts[2]
            out["key_present"] = len(parts) > 4 and parts[4] == "True"
            continue
        slot = "models" if parts[1] == "models" else "status"
        if parts[2] == "ERR":
            out[slot] = {"code": None, "ctype": "", "body": "",
                         "error": " ".join(parts[3:])[:200]}
        else:
            try:
                code = int(parts[2])
            except ValueError:
                continue
            rest = parts[3] if len(parts) > 3 else ""
            # `200 application/json {body…}` — the content type is the 4th token
            ctype = parts[3] if len(parts) > 3 and not rest.startswith("{") else ""
            body = " ".join(parts[4:]) if ctype else " ".join(parts[3:])
            out[slot] = {"code": code, "ctype": ctype, "body": body, "error": ""}
    return out


def judge_studio_probe(probe: dict[str, Any], key_var: str) -> tuple[str, str]:
    """(status, detail) for the container-side Studio probe.

    Two surfaces have to answer, because they prove different things: `/v1/models` proves an
    OpenAI-shaped server is there, and `/api/inference/images/status` is Studio's OWN management
    endpoint — a chat server or a search engine answers the first and 404s the second. A 2xx alone
    is not evidence the bot can paint (2026-12-05: SearXNG answered the host port with HTML).
    """
    base = probe.get("base") or "IMAGE_INFER_URL"
    models = probe.get("models")
    status = probe.get("status")
    said = f"with the key from {key_var}" if probe.get("key_present") else \
        "with NO key (.env sets none of IMAGE_INFER_API_KEY/INFER_API_KEY)"
    if models is None and status is None:
        return "SKIP", ("the probe printed no answer from inside the container — cannot exec into "
                         "the bot, so nothing about the bot's own network was measured")
    if models and models.get("error"):
        return "FAIL", (f"{base} is UNREACHABLE FROM THE BOT CONTAINER ({models['error']}) — the helper "
                         "REFUSES an image switch while Studio is down, so /image cannot paint. "
                         "(The host's own host.docker.internal is a different address: check from the "
                         "container, and look for another service publishing that host port.)")[:600]
    if models and models.get("code") in (401, 403):
        if probe.get("key_present"):
            return "FAIL", (f"{base}/models -> HTTP {models['code']} even though {key_var} was sent — "
                             "Studio rejects the credential the bot's own image calls use")
        return "INFO", (f"{base}/models -> HTTP {models['code']}: reachable and wants a key, but "
                         f"{key_var} is empty in .env")
    models_body = str((models or {}).get("body") or "")
    looks_like_models = "\"object\"" in models_body and "\"data\"" in models_body
    status_body = str((status or {}).get("body") or "")
    looks_like_studio = (status or {}).get("code") == 200 and "\"loaded\"" in status_body
    ctype = str((models or {}).get("ctype") or "").lower()
    if (models or {}).get("code") == 200 and not looks_like_models:
        return "FAIL", (f"{base}/models answered HTTP 200 but the body is not an OpenAI model list "
                         f"(content-type {ctype or '?'}, opens {models_body[:90]!r}) — something else "
                         "owns that port; the bot would send every image request to it")
    if looks_like_models and not looks_like_studio:
        return "FAIL", (f"{base}/models answers {said}, but Studio's management API "
                         f"(/api/inference/images/status) answered "
                         f"HTTP {(status or {}).get('code', 'nothing')} — not Studio: the helper's load "
                         "and switch calls would fail even though /v1 looks healthy")
    if looks_like_models and looks_like_studio:
        return "PASS", (f"{base} -> model list + Studio status, from INSIDE the bot container, {said}")
    code = (models or {}).get("code")
    if code is not None and not 200 <= code < 300:
        return "FAIL", (f"{base}/models -> HTTP {code} from inside the bot container — that is the "
                         "answer the bot's own image calls get, so /image cannot paint. A non-Studio "
                         "service publishing that host port answers exactly this way")
    return "INFO", (f"{base} -> HTTP {code} on the models path with a body this probe does not "
                     "recognise; read it rather than trusting a 2xx")


def check_studio(g: Gate) -> Result:
    """Can the BOT reach the image backend, and is the thing that answers really Studio?

    Measured on the host 2026-12-02: `GET http://host.docker.internal:8888/v1/models` answered
    **HTTP 401**. The gate had no way to say whether that meant "Studio wants a key" (it does) or
    "the key in .env is wrong", and reported INFO either way. It now sends the same header
    `bot_core/image_backend.py` sends.

    Measured 2026-12-05, and this is why the probe moved into the container: the host's
    `host.docker.internal:8888` reached Studio (HTTP 200) while the bot container's SAME url reached
    a SearXNG container that had published the host port first (HTTP 404 HTML). `studio` PASSed on
    the host side while every image request the bot made was refused by the helper. A reachability
    check has to run on the side that paints, and a 2xx alone is not identity evidence.
    """
    url = g.studio_url()
    if not url:
        return Result("studio", "SKIP", "IMAGE_INFER_URL is not in .env — the bot falls back to INFER_URL",
                      "AGENTS.md image backend")
    key_var = "IMAGE_INFER_API_KEY" if g.env.get("IMAGE_INFER_API_KEY") else "INFER_API_KEY"
    rc, out, err = g.container_probe(_STUDIO_PROBE, timeout=120)
    if rc == 127 or "no such service" in (out + err).lower() \
            or "is not running" in (out + err).lower():
        return Result("studio", "SKIP", "cannot exec into the bot container from here, and the HOST's "
                      "own view of the image backend is not the bot's (Docker NAT) — start the stack to "
                      "measure this", "AGENTS.md image backend")
    status, detail = judge_studio_probe(parse_studio_probe(out), key_var)
    return Result("studio", status, detail, "AGENTS.md image backend")


def check_logs_quiet(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("logs_quiet", "SKIP", "no bot logs in the window (is the bot running?)",
                      "P14_live_checkpoint §4")
    hits = scan_lines(text, QUIET_LINES_B)
    if hits:
        return Result("logs_quiet", "INFO", f"{len(hits)} line(s) — each one names the file, the chunk "
                        f"count and the exception, so write them down: {hits[:6]}",
                      "P14_live_checkpoint §4")
    return Result("logs_quiet", "PASS", f"none of the four §B lines in the last {g.opts.log_since}",
                  "P14_live_checkpoint §4")


def check_logs_import_shape(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("logs_import_shape", "SKIP", "no bot logs", "P14_live_checkpoint §10")
    hits = scan_lines(text, IMPORT_SHAPE_LINES)
    if hits:
        return Result("logs_import_shape", "FAIL", f"{hits[:4]} — §A's guarantee is module-level; a "
                      "deferred cycle made module-level imports then fails at CALL time",
                      "P14_live_checkpoint §10")
    return Result("logs_import_shape", "PASS", "no import-shape lines", "P14_live_checkpoint §10")


def check_logs_image_payload(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("logs_image_payload", "SKIP", "no bot logs", "P14_live_checkpoint §9")
    hits = [h for h in scan_lines(text, IMAGE_PAYLOAD_LINES) if "subscriptable" in h.lower()]
    if hits:
        return Result("logs_image_payload", "FAIL", f"{hits[:3]} — P11 §E6's shape: a 200 with an empty "
                      "payload escaped as a TypeError, a class _generate_one does not catch",
                      "P14_live_checkpoint §9")
    return Result("logs_image_payload", "PASS", "no `not subscriptable` line", "P14_live_checkpoint §9")


def check_logs_tracebacks(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("logs_tracebacks", "SKIP", "no bot logs", "P5_live_checkpoint §9")
    hits = [h for h in scan_lines(text, ("Traceback (most recent call last)",))
            if not any(frag.lower() in h.lower() for frag in g.opts.expected_tracebacks)]
    # scan_lines returns the matching line; a traceback's interesting text is AFTER it, so report
    # how many and where to look rather than pretending the header line is the diagnosis.
    if hits:
        count = text.lower().count("traceback (most recent call last)")
        return Result("logs_tracebacks", "FAIL", f"{len(hits)} unexpected traceback header(s) in the last "
                        f"{g.opts.log_since} (total in window: {count}) — run "
                        "`docker compose logs bot` and read the frames; --expect-traceback TEXT "
                        "acknowledges a known-benign line out loud",
                      "P5_live_checkpoint §9")
    return Result("logs_tracebacks", "PASS", "no tracebacks", "P5_live_checkpoint §9")


def check_logs_shutdown(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("logs_shutdown", "SKIP", "no bot logs", "P14_live_checkpoint §5")
    seen_stop = scan_lines(text, SHUTDOWN_OK_LINES)
    failures = scan_lines(text, SHUTDOWN_FAIL_LINES)
    if failures:
        return Result("logs_shutdown", "FAIL", f"{failures[:2]} — §B5 named the exception for a reason; "
                      "the client is still reset either way, so this is a real close failure",
                      "P14_live_checkpoint §5")
    if not seen_stop:
        if not g.opts.allow_restart:
            return Result("logs_shutdown", "SKIP", "no shutdown in this log window; §5 needs one. "
                          "--allow-restart lets this script run `docker compose restart bot`",
                          "P14_live_checkpoint §5")
        return Result("logs_shutdown", "SKIP", "no shutdown in this window", "P14_live_checkpoint §5")
    return Result("logs_shutdown", "PASS", f"{len(seen_stop)} clean-shutdown line(s), no close failure "
                  "(and `Closing the shared embeddings client failed` absent is the shape of §B5)",
                  "P14_live_checkpoint §5")


def check_logs_fill_counts(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("logs_fill_counts", "SKIP", "no bot logs", "P14_live_checkpoint §6")
    status, detail = judge_fill(parse_fill_lines(text))
    return Result("logs_fill_counts", status, detail, "P14_live_checkpoint §6")


def check_legacy_anchor_log(g: Gate) -> Result:
    text = g.compose_logs()
    if not text:
        return Result("legacy_anchor_log", "SKIP", "no bot logs", "P14_live_checkpoint §7")
    hits = scan_lines(text, ("legacy single-paragraph form",))
    if not hits:
        return Result("legacy_anchor_log", "INFO", "no legacy-anchor announcement in this window "
                      "(the loader announces one at load time; check 9s probe answers for the whole vault)",
                      "P14_live_checkpoint §7")
    return Result("legacy_anchor_log", "INFO", f"{len(hits)} announcement line(s): {hits[:3]}",
                  "P14_live_checkpoint §7")


_PROBE_ANCHORS = """
from bot_core.images import _load_anchors
from bot_core.image_prompt import _split, has_negation
anchors = _load_anchors()
legacy = [a for a in anchors.values() if not getattr(a, 'typed', True)]
print(f"anchors: {len(anchors)} | legacy (single-paragraph): {len(legacy)}")
for a in legacy:
    clauses = _split(a.blob)
    negated = [c for c in clauses if has_negation(c)]
    print(f"  {a.name}: {len(clauses)} clause(s); negated: {negated or 'none'}")
"""

_PROBE_PERMS = """
from bot_core.perms_report import CHECKS
import discord
names = {a for a, _l, _r in CHECKS}
missing = [a for a in names if not hasattr(discord.Permissions, a)]
print("CHECKS:", len(CHECKS), "not a real discord.Permissions attribute:", missing)
"""


def check_perms_table(g: Gate) -> Result:
    rc, out, err = g.container_probe(_PROBE_PERMS)
    if rc == 127 or "no such service" in (out + err).lower():
        return Result("perms_table", "SKIP", "cannot exec into the bot container from here",
                      "P14_live_checkpoint §8")
    if rc and not g.compose_rows():
        # The stack reported nothing: there is no container to exec into, which is not a verdict about
        # the table. On a host where compose answers and `bot` is missing, the probe's own words show.
        return Result("perms_table", "SKIP", "no containers are reported, so there is no bot container "
                      "to exec into", "P14_live_checkpoint §8")
    m = re.search(r"not a real discord\.Permissions attribute:\s*(\[.*\])", out)
    if not m:
        return Result("perms_table", "SKIP", f"probe printed no answer (exit {rc}): {(err or out)[:160]}",
                      "P14_live_checkpoint §8")
    missing = m.group(1).strip()
    if missing == "[]":
        n = re.search(r"CHECKS:\s*(\d+)", out)
        return Result("perms_table", "PASS", f"{n.group(1) if n else '?'} CHECKS names all resolve on the "
                      "container's own discord.Permissions", "P14_live_checkpoint §8")
    return Result("perms_table", "FAIL", f"{missing} — a typo in this table is invisible: _read_perms() "
                  "reads each entry with getattr(perms, attr, None), so the permission is permanently "
                  "'unknown' in the report a human uses", "P14_live_checkpoint §8")


def check_anchor_shape(g: Gate) -> Result:
    rc, out, err = g.container_probe(_PROBE_ANCHORS)
    if rc == 127 or "no such service" in (out + err).lower():
        return Result("anchor_shape", "SKIP", "cannot exec into the bot container from here",
                      "P14_live_checkpoint §7")
    if rc and not g.compose_rows():
        return Result("anchor_shape", "SKIP", "no containers are reported, so there is no bot container "
                      "to exec into", "P14_live_checkpoint §7")
    n_anchors, n_legacy, per_name = parse_anchor_probe(out)
    if n_anchors is None:
        return Result("anchor_shape", "SKIP", f"probe printed no answer (exit {rc}): {(err or out)[:160]}",
                      "P14_live_checkpoint §7")
    if n_legacy == 0:
        return Result("anchor_shape", "PASS", f"{n_anchors} anchors, all typed — §E1 is a latent fix "
                      "that is now safe to keep", "P14_live_checkpoint §7")
    one_clause = [name for name, clauses in per_name if clauses <= 1]
    if one_clause:
        return Result("anchor_shape", "FAIL", f"legacy anchor(s) {one_clause} come back as ONE clause: "
                      "that is §E1's incident shape (a list handed to _split, which walks it character "
                      "by character). Typing those sheets is the fix that matters",
                      "P14_live_checkpoint §7")
    return Result("anchor_shape", "INFO", f"{n_anchors} anchors, {n_legacy} legacy; clause counts "
                  f"{[c for _n, c in per_name]} — split works, but {n_legacy} sheet(s) should be typed",
                  "P14_live_checkpoint §7")


def check_helper_malformed(g: Gate) -> Result:
    if not g.opts.allow_helper_post:
        return Result("helper_malformed", "SKIP", "this check POSTs to /mode. Four malformed bodies are "
                      "rejected before anything reaches the switcher — but a POST at the endpoint that "
                      "owns a GPU is not a read, so it is opt-in", "P14_live_checkpoint §3")
    bad_bodies = [b"null", b'"image"', b'["rag"]', b"{"]
    rows: list[str] = []
    bad: list[str] = []
    for body in bad_bodies:
        status, out, err = g.http(g.helper_url(), method="POST", body=body)
        label = body.decode()
        if status == 400:
            rows.append(f"{label!r} -> 400")
        elif status is None:
            bad.append(f"{label!r} -> connection closed ({err}) — that is the PRE-§E2 shape: the CLI "
                       "reported a helper outage for a request the CLI itself malformed")
        else:
            bad.append(f"{label!r} -> HTTP {status}: {out[:80]}")
    if bad:
        return Result("helper_malformed", "FAIL", "; ".join(bad) + (" | " + "; ".join(rows) if rows else ""),
                      "P14_live_checkpoint §3")
    return Result("helper_malformed", "PASS", "; ".join(rows) + " (each body names the problem; the "
                  "switcher is not reached)", "P14_live_checkpoint §3")


def check_emulated_commands(g: Gate) -> Result:
    """Drive the WHOLE slash-command surface INSIDE the running container, tier by tier.

    `scripts/e2e_emulate.py --all` reads the scenario table in `scripts/e2e_scenarios.py` (one
    scenario per command, checked against the tree by the suite) and reports PASS/FAIL/SKIP.
    `--emulate` runs the read-only `safe` tier — dispatch, item tables, KB listing, the roster.
    `--allow-chat` adds `chat,image`: /ai, /translate, /summarize, /ocr and a **dry**
    /generate_image (the rewrite runs, nothing is painted, the 4070 is never switched).

    Opt-in because the harness writes history entries under its fake channel key (test artifacts
    in the real history file), and because a chat-tier run spends real inferences. The `mutating`,
    `heavy` and `paint` tiers are never run here: they write state or own the 4070.
    """
    if not g.opts.emulate:
        return Result("emulated_commands", "SKIP",
                      "opt-in: `--emulate` drives the whole command surface in the container via "
                      "scripts/e2e_emulate.py --all (safe tier; --allow-chat adds /ai, /translate, "
                      "/summarize, /ocr and a dry /generate_image). It writes history under the "
                      "harness's fake channel key; the mutating/heavy/paint tiers are never "
                      "automated.", "docs/e2e-testing.md §1")
    tiers = EMULATE_CHAT_TIERS if g.opts.allow_chat else EMULATE_DEFAULT_TIERS
    rc, out, err = g.run(["docker", "compose", "exec", "-T", "bot", "python",
                          "scripts/e2e_emulate.py", "--all", "--tiers", tiers], timeout=1200)
    text = (out + err).strip()
    if "not running" in text.lower() or "no such service" in text.lower():
        return Result("emulated_commands", "SKIP", "the bot container is not reachable from here",
                      "docs/e2e-testing.md §1")
    summary = next((ln.strip() for ln in text.splitlines() if "scenario(s) passed" in ln), "")
    failed = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("FAILED")]
    if rc == 0:
        return Result("emulated_commands", "PASS",
                      f"{summary or 'all scenarios passed'} — tiers {tiers}; real dispatch and "
                      "retrieval inside the container, nothing posted to Discord",
                      "docs/e2e-testing.md §1")
    detail = "; ".join(failed) if failed else (summary or f"exit {rc}")
    return Result("emulated_commands", "FAIL", detail[:400], "docs/e2e-testing.md §1")


def check_emulated_full_surface(g: Gate) -> Result:
    """The mutating and heavy tiers — the half of the surface where the WRITES happen.

    `scripts/e2e_full.py` copies the knowledge base (index included) into
    `data/.e2e_scratch/run-<ts>/`, points every writable setting at that copy through
    `docker compose exec -e` before `import main`, runs the tiers, and then proves the
    isolation: the production history/session/reminder/item stores must be byte-for-byte
    untouched (size+mtime) and the scratch tree must hold the writes. `paint` and
    `discord` are refused by name — the first owns the 4070, the second needs a logged-in
    client for /sync (a mock run would report its failure reply as a pass).
    """
    if not g.opts.e2e_full:
        return Result("emulated_full_surface", "SKIP",
                      "opt-in: `--e2e-full` runs scripts/e2e_full.py — the whole surface INCLUDING "
                      "the mutating and heavy tiers, against a scratch copy of the KB (nothing "
                      "writes production). `--e2e-tiers all` adds /reindex_kb (~8 min).",
                      "docs/e2e-testing.md §3")
    rc, out, err = g.run([sys.executable, str(ROOT / "scripts" / "e2e_full.py"),
                          "--tiers", g.opts.e2e_tiers, "--json"], timeout=7200)
    text = out + err
    summary: dict[str, Any] | None = None
    for line in out.splitlines():
        if line.startswith("E2E_FULL_JSON="):
            try:
                summary = json.loads(line[len("E2E_FULL_JSON="):])
            except json.JSONDecodeError:
                summary = None
    if summary is None:
        return Result("emulated_full_surface", "FAIL",
                      f"no E2E_FULL_JSON line (exit {rc}): {_tail_lines(text, 2) or 'no output'}",
                      "docs/e2e-testing.md §3")
    detail = (f"{summary.get('passed', 0)} passed"
              + (f", {summary['failed']} FAILED: {'; '.join(summary.get('failures') or [])}"
                 if summary.get("failed") else "")
              + f" — tiers {','.join(summary.get('tiers') or [])}")
    if summary.get("production_changed"):
        detail += f"; PRODUCTION MOVED: {summary['production_changed']}"
    if summary.get("ok") and rc == 0:
        return Result("emulated_full_surface", "PASS", detail, "docs/e2e-testing.md §3")
    return Result("emulated_full_surface", "FAIL", detail, "docs/e2e-testing.md §3")


def check_restart_shutdown(g: Gate) -> Result:
    if not g.opts.allow_restart:
        return Result("restart_shutdown", "SKIP", "needs `docker compose restart bot`: §4 and §5 both "
                      "want a FRESH boot (the §B lines are quiet-on-healthy checks, and the index must "
                      "finish loading). --allow-restart unlocks it", "P14_live_checkpoint §4–§5")
    rc, out, err = g.run(["docker", "compose", "restart", "bot"], timeout=300)
    if rc != 0:
        return Result("restart_shutdown", "FAIL", f"restart failed (exit {rc}): {(err or out)[:200]}",
                      "P14_live_checkpoint §4–§5")
    return Result("restart_shutdown", "INFO", "bot restarted; re-run the log checks after the index "
                  "loads (~25 s)", "P14_live_checkpoint §4–§5")


CHECKS: tuple[Check, ...] = (
    Check("dev_tools", "P17 §1/§2", check_dev_tools),
    Check("type_gate", "P14_live_checkpoint §1", check_type_gate),
    Check("lint", "sweep gate", check_lint),
    Check("suite", "00_baseline.md gate block", check_suite),
    Check("rehearsals", "P15 §1", check_rehearsals),
    Check("compose_services", "P14_live_checkpoint §2", check_compose_services),
    Check("helper_mode", "P14_live_checkpoint §2", check_helper_mode),
    Check("rag_sidecars", "AGENTS.md GPU split", check_rag_sidecars),
    Check("studio", "AGENTS.md image backend", check_studio),
    Check("logs_quiet", "P14_live_checkpoint §4", check_logs_quiet),
    Check("logs_shutdown", "P14_live_checkpoint §5", check_logs_shutdown),
    Check("logs_fill_counts", "P14_live_checkpoint §6", check_logs_fill_counts),
    Check("legacy_anchor_log", "P14_live_checkpoint §7", check_legacy_anchor_log),
    Check("logs_import_shape", "P14_live_checkpoint §10", check_logs_import_shape),
    Check("logs_image_payload", "P14_live_checkpoint §9", check_logs_image_payload),
    Check("logs_tracebacks", "P5_live_checkpoint §9", check_logs_tracebacks),
    Check("perms_table", "P14_live_checkpoint §8", check_perms_table),
    Check("anchor_shape", "P14_live_checkpoint §7", check_anchor_shape),
    Check("helper_malformed", "P14_live_checkpoint §3", check_helper_malformed),
    Check("emulated_commands", "docs/e2e-testing.md §1", check_emulated_commands),
    Check("emulated_full_surface", "docs/e2e-testing.md §3", check_emulated_full_surface),
    Check("restart_shutdown", "P14_live_checkpoint §4–§5", check_restart_shutdown),
)


def run_checks(g: Gate, only: Sequence[str] = (), *, with_suite: bool = True) -> list[Result]:
    results: list[Result] = []
    for chk in CHECKS:
        if only and chk.name not in only:
            continue
        if chk.name == "suite" and not with_suite:
            results.append(Result("suite", "SKIP", "skipped by --fast", chk.doc))
            continue
        # perf_counter(), not monotonic(): on Windows `time.monotonic()` is GetTickCount64 with a
        # ~15.6 ms tick, so two reads around a sub-tick check are EQUAL and `res.secs` is 0.0 — the
        # row then printed no cost at all and `test_the_banner_says_what_interpreter_and_how_long`
        # failed on the host (suite312b.log, P18). perf_counter is QueryPerformanceCounter there.
        started = time.perf_counter()
        try:
            res = chk.fn(g)
            res.secs = time.perf_counter() - started
            results.append(res)
        except PermissionError as exc:          # noqa: BLE001 — a refusal is a RESULT, not a crash
            results.append(Result(chk.name, "SKIP", str(exc), chk.doc))
        except Exception as exc:                # noqa: BLE001 — one unreachable service must not end the run
            results.append(Result(chk.name, "SKIP", f"check itself failed: {type(exc).__name__}: {exc}",
                                  chk.doc))
    return results


def tally(results: Iterable[Result]) -> dict[str, int]:
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "INFO": 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts


#: The interpreter the deployment runs on (`Dockerfile`: `FROM python:3.12-slim`). A type gate or a
#: suite run on any other interpreter is a DIFFERENT measurement, and §6 of the sweep report says so;
#: the gate now says it too, on the same screen.
TARGET_PYTHON = (3, 12)

#: The checks that measure this interpreter instead of a service. If all of them SKIP, the script is
#: not running in the project venv — which is the usual reason a "run" finished instantly.
LOCAL_CHECKS = ("dev_tools", "type_gate", "lint", "suite", "rehearsals")


def _venv_notes(root: pathlib.Path, executable: str) -> list[str]:
    """Notes about the folder this repo keeps its interpreter in, printed with the run.

    Measured on the host 2026-12-02: `\\.venv\\Scripts\\python.exe -V` printed NOTHING and exited at
    once, so a gate run looked like it had finished instantly. The folder explained it — `.venv`
    carried a Windows venv (`Scripts/`, Sep–Oct) AND a Unix one (`bin/python` -> a path that exists
    only inside the sandbox), because an agent sharing the host's working tree had run a `venv` create
    into it. A launcher whose base interpreter is gone fails without a word. A run that cannot be
    seen failing has to describe the shape of the thing it is running on."""
    venv = root / ".venv"
    if not venv.is_dir():
        return ["  no .venv in this repo: the local checks run on the interpreter you invoked"]
    notes: list[str] = []
    scripts, unix = venv / "Scripts", venv / "bin"
    if scripts.is_dir() and unix.is_dir():
        link = unix / "python"
        if link.is_symlink() and not link.exists():
            notes.append(f"  WARN {link} is a link to {link.resolve()} which does not exist on this "
                         "machine")
        notes.append("  WARN .venv carries TWO venv layouts in one folder (Scripts/ and bin/): a tool "
                     "from the other side of the mount ran `python -m venv` into the host's own venv. "
                     "That can leave the launcher pointing at an interpreter that is not installed, and "
                     "that fails silently — no output, instant exit. Rebuild it: "
                     r"Remove-Item -Recurse -Force .\.venv; py -3.12 -m venv .venv")
    win_py = scripts / "python.exe"
    exe = pathlib.Path(executable)
    if win_py.is_file():
        try:
            same = win_py.resolve() == exe.resolve()
        except OSError:
            same = False
        if not same:
            notes.append(f"  note this run is NOT .venv's python: it is {exe}, and the local checks "
                         "(lint especially) run on what THAT interpreter has installed")
    elif unix.is_dir() and not scripts.is_dir():
        notes.append("  WARN .venv has no Scripts/python.exe — it is a Unix-layout venv, which cannot "
                     "be the one a Windows host runs")
    cfg = venv / "pyvenv.cfg"
    if cfg.is_file():
        m = re.search(r"version_info\s*=\s*(\d+)\.(\d+)", cfg.read_text(encoding="utf-8",
                                                                         errors="backslashreplace"))
        if m and exe.name.lower().startswith("python") and venv in exe.parents:
            claimed = f"{m.group(1)}.{m.group(2)}"
            if not sys.version.split()[0].startswith(claimed + "."):
                notes.append(f"  WARN pyvenv.cfg says version_info {claimed} but the interpreter "
                             f"answering inside .venv is {sys.version.split()[0]}")
    return notes


def _run_notes(gate: Gate, results: list[Result], wall: float) -> list[str]:
    """What this run actually measured, said before the table. An empty-looking run should be
    self-diagnosing: interpreter, repo root, wall time, and what the SKIPs mean."""
    notes = [f"python {sys.version.split()[0]}  {sys.executable}",
             f"repo {gate.root}  checks {len(results)}  wall {wall:.1f}s"]
    notes += _venv_notes(gate.root, sys.executable)
    here = sys.version_info[:2]
    if here != TARGET_PYTHON:
        notes.append(f"WARN interpreter {here[0]}.{here[1]} is not the deployment's "
                     f"{TARGET_PYTHON[0]}.{TARGET_PYTHON[1]} (Dockerfile: python:3.12-slim) — the type "
                     f"gate and the suite are measuring an interpreter the bot does not run on")
    if results and not any(r.name in LOCAL_CHECKS and r.status != "SKIP" for r in results) \
            and any(r.name in LOCAL_CHECKS for r in results):
        notes.append("WARN every local check SKIPped: this python has no mypy / ruff / pytest in it, "
                     "or it is not the repo's .venv. Check `python -V` and "
                     r"`Test-Path .venv\Scripts\python.exe`")
    if results and not any(r.status != "SKIP" for r in results):
        notes.append(f"HOLLOW RUN: 0 of {len(results)} checks measured anything. That is not a pass and "
                     f"not a failure — read the SKIP reasons (no docker daemon here, stack not up, "
                     f"or wrong python)")
    if gate.ps_exit is not None:
        notes.append(f"`docker compose ps` exit {gate.ps_exit}: "
                     f"{len(gate.compose_rows())} container(s)"
                     + (f" — {gate.ps_error}" if gate.ps_error else ""))
    return notes


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the sweep's host-side half in one command.")
    p.add_argument("--fast", action="store_true", help="skip the pytest suite (everything else runs)")
    p.add_argument("--json", action="store_true", help="machine-readable results")
    p.add_argument("--only", default="", help="comma-separated check names")
    p.add_argument("--since", default="30m", help="log window for the log checks (default 30m)")
    p.add_argument("--allow-restart", action="store_true",
                   help="unlock `docker compose restart bot` / `up` / `start`")
    p.add_argument("--allow-helper-post", action="store_true",
                   help="unlock the malformed-body POSTs to the gpu-switch helper (P14 §3)")
    p.add_argument("--emulate", action="store_true",
                   help="drive /item_stats, /list_kb_docs, /character and /help inside the container "
                        "(scripts/e2e_emulate.py). Writes history entries under the harness's fake "
                        "channel key — read docs/e2e-testing.md §1 first")
    p.add_argument("--allow-chat", action="store_true",
                   help="with --emulate, also drive /ai (spends a real inference on the chat backend)")
    p.add_argument("--e2e-full", action="store_true",
                   help="run scripts/e2e_full.py: every tier that WRITES, isolated against a scratch "
                        "copy of the KB. Spends real inferences (chat tier) and copies ~430 MB")
    p.add_argument("--e2e-tiers", default="safe,chat,image,mutating",
                   help="tiers for --e2e-full ('all' adds the heavy index work, ~8 min): "
                        "default safe,chat,image,mutating")
    p.add_argument("--expect-traceback", action="append", default=[],
                   help="a traceback fragment this repo KNOWS to be benign (repeatable; each one is "
                        "printed in the run, so an acknowledgement is never silent)")
    p.add_argument("--suite-timeout", type=int, default=3600,
                   help="seconds the suite check may take before it is reported as a hang (default 3600)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="echo every subprocess (command, exit code, seconds) to stderr. Use it once "
                        "to see what a real run costs; a run that costs ~0s measured nothing")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # The console is cp1252 on Windows. Ask the streams themselves to escape what they cannot write;
    # _emit is the belt. A gate that has already done the measuring must not die on the way out.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):  # pragma: no cover - a replaced sys.stdout in tests
            pass
    opts = Options(
        suite=not args.fast,
        allow_restart=args.allow_restart,
        allow_helper_post=args.allow_helper_post,
        log_since=args.since,
        emulate=args.emulate,
        allow_chat=args.allow_chat,
        e2e_full=args.e2e_full,
        e2e_tiers=args.e2e_tiers,
        expected_tracebacks=tuple(args.expect_traceback),
        suite_timeout=args.suite_timeout,
        verbose=args.verbose,
    )
    gate = Gate(opts)
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    started = time.perf_counter()
    results = run_checks(gate, only, with_suite=opts.suite)
    notes = _run_notes(gate, results, time.perf_counter() - started)
    counts = tally(results)
    counts_line = (f"PASS {counts.get('PASS', 0)}   FAIL {counts.get('FAIL', 0)}   "
                   f"SKIP {counts.get('SKIP', 0)}   INFO {counts.get('INFO', 0)}")

    if args.json:
        # stdout stays a pure JSON array so it can be redirected into a file; the banner and the
        # tally go to STDERR, so `--json > gate.json` is never a silent terminal.
        _emit(sys.stdout, json.dumps([r.__dict__ for r in results], indent=2))
        for note in notes:
            _emit(sys.stderr, note)
        _emit(sys.stderr, counts_line)
    else:
        _emit(sys.stdout, f"\nhost gate — {gate.root}")
        for note in notes:
            _emit(sys.stdout, f"  {note}")
        if opts.expected_tracebacks:
            _emit(sys.stdout, f"  acknowledged tracebacks: {list(opts.expected_tracebacks)}")
        _emit(sys.stdout, "")
        for r in results:
            _emit(sys.stdout, r.line(timing=True))
        _emit(sys.stdout, "")
        _emit(sys.stdout, f"  {counts_line}")
        _emit(sys.stdout, "\n  NEEDS A PERSON (a green run here does not cover these):")
        for label, doc in NEEDS_A_PERSON:
            _emit(sys.stdout, f"    - {label}   [{doc}]")
        skipped = sum(1 for r in results if r.status == "SKIP")
        _emit(sys.stdout, "\n  A SKIP is this sandbox-or-host boundary, not a pass. Read the reasons:")
        _emit(sys.stdout, f"  this run SKIPped {skipped} of {len(results)} checks and exited "
              f"{1 if any(r.status == 'FAIL' for r in results) else 0}"
              " — a SKIP is never counted as a pass.")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
