"""Code review §1.5 + §1.10 — startup guards.

§1.5  The single-instance lock must NOT rely on a port check (nothing ever
       bound port 18765).  It should use only the PID file.
§1.10 Importing ``main`` in a test environment must NOT attach file log
       handlers that would pollute ``logs/bot.log`` / ``logs/dev.log``.
"""
from __future__ import annotations

import inspect
import logging
import os
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent


# ── §1.5  No dead port check ────────────────────────────────────────────

class TestSingleInstanceLock:

    def test_enforce_single_instance_exists(self):
        import main
        assert callable(main._enforce_single_instance)

    def test_no_port_check_in_enforce_single_instance(self):
        """The source of _enforce_single_instance must not contain a
        socket connect to a hard-coded port (the dead 18765 check)."""
        import main
        src = inspect.getsource(main._enforce_single_instance)
        # A port check would require socket creation + connect.  Neither
        # should appear (the explanatory comment may mention the old port).
        assert "socket." not in src, "no socket-based port check expected"
        assert ".connect(" not in src, "no .connect() port probe expected"

    def test_pidfile_path_is_absolute(self):
        import main
        assert main.PIDFILE.is_absolute(), "PIDFILE must be an absolute path"
        assert main.PIDFILE.parent == REPO

    def test_stale_pidfile_is_cleaned(self, tmp_path, monkeypatch):
        """A PID file with a dead PID should be unlinked and the bot
        should be able to (re-)acquire the lock."""
        import main

        # Point PIDFILE at a temp file
        stale = tmp_path / ".bot.pid"
        stale.write_text(str(os.getpid() + 999999))  # almost certainly not a live PID
        monkeypatch.setattr(main, "PIDFILE", stale)

        # os.kill(pid, 0) on a non-existent PID raises ProcessLookupError
        main._enforce_single_instance()

        # After a clean acquire the PID file should contain our own PID
        assert stale.exists()
        assert int(stale.read_text()) == os.getpid()

    def test_live_pidfile_causes_exit(self, tmp_path, monkeypatch):
        """If the PID file points to a *live* process (not us), the function
        must call sys.exit(1)."""
        import subprocess
        import sys as _sys

        import main

        # A genuinely different live process (our own PID is treated as a
        # stale self-file — see test_own_pidfile_is_treated_as_stale).
        proc = subprocess.Popen([_sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            live = tmp_path / ".bot.pid"
            live.write_text(str(proc.pid))
            monkeypatch.setattr(main, "PIDFILE", live)

            with pytest.raises(SystemExit) as exc:
                main._enforce_single_instance()
            assert exc.value.code == 1
        finally:
            proc.terminate()
            proc.wait()

    def test_own_pidfile_is_treated_as_stale(self, tmp_path, monkeypatch):
        """Container PID-1 regression: when the bot runs as PID 1 and the
        writable layer survives a `docker compose restart`, the stale file
        holds our OWN pid — os.kill(pid, 0) would always 'succeed' against
        ourselves and the bot would exit-loop forever.  The file must be
        treated as stale and the lock (re-)acquired."""
        import main

        own = tmp_path / ".bot.pid"
        own.write_text(str(os.getpid()))
        monkeypatch.setattr(main, "PIDFILE", own)

        main._enforce_single_instance()  # must NOT raise SystemExit

        assert int(own.read_text()) == os.getpid()


# ── §1.10  No file-handler pollution in tests ───────────────────────────

class TestLogHygiene:

    def test_no_file_handlers_on_root(self):
        """After importing main (which conftest does via BOT_NO_LOG_FILES=1),
        the root logger must NOT have any FileHandler attached."""
        # main is already imported (conftest imports it, and we imported it
        # above).  Verify no FileHandler slipped in.
        import main  # noqa: F401  (force import)
        root = logging.getLogger()
        file_handlers = [
            h for h in root.handlers if isinstance(h, logging.FileHandler)
        ]
        assert not file_handlers, (
            f"root logger has {len(file_handlers)} FileHandler(s) — "
            "BOT_NO_LOG_FILES should prevent this"
        )

    def test_bot_no_log_files_env_respected_in_source(self):
        """main.py source must reference BOT_NO_LOG_FILES."""
        src = (REPO / "main.py").read_text(encoding="utf-8")
        assert "BOT_NO_LOG_FILES" in src

    def test_conftest_sets_bot_no_log_files(self):
        """conftest.py must set BOT_NO_LOG_FILES=1 before importing main."""
        src = (REPO / "tests" / "conftest.py").read_text(encoding="utf-8")
        assert "BOT_NO_LOG_FILES" in src


# ── P17 §4  The liveness probe must not touch the process it is asking about ──

class TestThePidLivenessProbeIsNotDestructive:
    """`_pid_is_alive` decided, for every lock check and every P10 rehearsal, whether a PID was a
    live process. `os.kill(pid, 0)` is a probe only on POSIX: on Windows CPython routes any signal
    that is not CTRL_C_EVENT/CTRL_BREAK_EVENT through `OpenProcess` + **`TerminateProcess`**, so the
    probe KILLED the process it was asking about and reported it alive. On a Windows host that meant
    the single-instance guard terminated the other bot instance instead of declining to start."""

    def test_the_probe_leaves_a_live_process_running(self):
        import subprocess
        import sys as s

        import main
        proc = subprocess.Popen([s.executable, "-c", "import time; time.sleep(30)"])
        try:
            assert main._pid_is_alive(proc.pid) is True
            assert proc.poll() is None, "the probe killed the process it was asking about"
        finally:
            proc.kill()
            proc.wait()

    def test_windows_never_reaches_os_kill(self, monkeypatch):
        import os

        import main
        touched = []
        monkeypatch.setattr(main.os, "name", "nt")
        monkeypatch.setattr(os, "kill", lambda pid, sig: touched.append((pid, sig)))
        monkeypatch.setattr(main, "_win_pid_is_alive", lambda pid: True)
        assert main._pid_is_alive(4321) is True
        assert touched == [], "on Windows os.kill(pid, 0) is TerminateProcess, not a probe"

    def test_the_windows_answer_comes_from_the_exit_code_not_from_a_signal(self):
        import inspect

        import main
        src = inspect.getsource(main._win_pid_is_alive)
        assert "OpenProcess" in src and "GetExitCodeProcess" in src
        assert "TerminateProcess" not in src and "os.kill" not in src
        # Line-shaped check, because the docstring also QUOTES `os.kill(pid, 0)` — a substring
        # search would find the mention inside the explanation, not the call in the code.
        lines = [l.strip() for l in inspect.getsource(main._pid_is_alive).splitlines()]
        nt = next(i for i, l in enumerate(lines) if l.startswith('if os.name == "nt"'))
        kill = next(i for i, l in enumerate(lines) if l.startswith("os.kill(pid, 0)"))
        assert nt < kill, "the platform branch has to come before the POSIX probe"

    def test_posix_answers_are_still_posix_answers(self, monkeypatch):
        import main
        # The function branches on `os.name` BEFORE it ever reaches `os.kill`, so on a Windows
        # checkout this test has to name the platform it is measuring — otherwise it exercises
        # the Windows probe and fails for a reason that is not about the POSIX branch at all
        # (suite312b.log, P18). The nt half is named that way in the test above.
        monkeypatch.setattr(main.os, "name", "posix")
        assert main._pid_is_alive(0) is False
        assert main._pid_is_alive(-1) is False
        monkeypatch.setattr(main.os, "kill", lambda pid, sig: (_ for _ in ()).throw(
            ProcessLookupError()))
        assert main._pid_is_alive(4321) is False, "no such process"
        monkeypatch.setattr(main.os, "kill", lambda pid, sig: (_ for _ in ()).throw(
            PermissionError(1, "not ours")))
        assert main._pid_is_alive(4321) is True, "someone else's process is alive"

    def test_the_rehearsal_that_proved_the_probe_now_asks_the_same_question(self):
        """The P10 rehearsal's third lock shape runs a real child and writes its PID into the lock.
        Under the Windows probe that child was killed by the check that was proving it alive — the
        rehearsal can only assert liveness through the production helper."""
        src = (REPO / "scripts" / "qa_p10_main_rehearsal.py").read_text(encoding="utf-8")
        assert "victim = subprocess.Popen" in src, "a REAL live process, not a guessed PID"
        assert "reading the lock did not touch the process it names" in src, (
            "the rehearsal must check that the guard left the process it probed running — "
            "under the old probe this passed on Windows while the child was being killed")


class TestTheWindowsLivenessProbe:
    """`_win_pid_is_alive` is the half of the guard that runs on the deployment host's Windows dev
    start, and it is unreachable from a Linux test runner. Driven through a stub of the two kernel32
    calls it makes — which pins the API usage (limited-information query, exit-code 259 as "still
    running", the handle always closed) without pretending to be a Windows process table.
    """

    class _Kernel:
        def __init__(self, handle: int, code: int, ok: bool = True, raise_after: bool = False):
            self.handle, self.code, self.ok = handle, code, ok
            self.raise_after = raise_after
            self.opened: list[tuple[int, bool, int]] = []
            self.closed: list[int] = []

        def OpenProcess(self, access, inherit, pid):
            self.opened.append((access, inherit, pid))
            return self.handle

        def GetExitCodeProcess(self, handle, out):
            if self.raise_after:
                raise OSError(5, "Access is denied")
            out.value = self.code
            return 1 if self.ok else 0

        def CloseHandle(self, handle):
            self.closed.append(handle)

    def _drive(self, monkeypatch, kernel):
        import ctypes

        import main
        # `raising=False` because ctypes.windll does not exist on Linux at all — which is the whole
        # reason this class drives the probe through a stub instead of running it.
        monkeypatch.setattr(ctypes, "windll", type("W", (), {"kernel32": kernel}), raising=False)
        # `byref` hands the API a pointer to the c_ulong. In here it hands back the c_ulong itself,
        # so the stub can write the exit code where the probe reads it.
        monkeypatch.setattr(ctypes, "byref", lambda obj: obj)
        return main._win_pid_is_alive(4321)

    def test_a_process_still_running_is_alive(self, monkeypatch):
        k = self._Kernel(handle=1234, code=259)      # STILL_ACTIVE
        assert self._drive(monkeypatch, k) is True
        assert k.opened == [(0x1000, False, 4321)], "query-limited: the least access that can ask"
        assert k.closed == [1234], "the handle is closed whatever the answer was"

    def test_a_process_that_already_exited_is_not_alive(self, monkeypatch):
        assert self._drive(monkeypatch, self._Kernel(handle=1234, code=0)) is False

    def test_a_pid_the_os_refuses_to_open_is_not_alive(self, monkeypatch):
        k = self._Kernel(handle=0, code=0)
        assert self._drive(monkeypatch, k) is False
        assert k.closed == [], "no handle to close"

    def test_a_kernel_that_refuses_the_question_is_not_alive(self, monkeypatch):
        assert self._drive(monkeypatch, self._Kernel(handle=1234, code=259, ok=False)) is False

    def test_a_failure_after_opening_still_closes_the_handle(self, monkeypatch):
        """The handle leak is the bug this test is for: a probe that leaks handles on a long-lived
        bot is a slow leak with no symptom."""
        k = self._Kernel(handle=1234, code=259, raise_after=True)
        assert self._drive(monkeypatch, k) is False
        assert k.closed == [1234]
