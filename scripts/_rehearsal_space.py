"""Temp-space helpers shared by the offline rehearsal scripts (quality sweep P17 §3).

Run: not run by hand. `scripts/qa_p5_session_rehearsal.py` and
`scripts/qa_p10_main_rehearsal.py` import it; the other rehearsals already asked
`tempfile` for their scratch space.

Why this exists — measured on the host on 2026-12-02, the first run of
`scripts/host_gate.py`, where `rehearsals` came back FAIL with nothing but "exit 1" for four of the
five scripts. Each rehearsal was written inside a Linux sandbox and each carried a POSIX assumption
that a Windows host does not honour:

  * `qa_p5_session_rehearsal.py` worked under `/tmp/p5/install`. On Windows that resolves to
    a folder at the root of the drive (`C:/tmp/p5/install`), and creating a folder at the root of a drive is not something a normal user
    is allowed to do.
  * removing that tree then died with
    `PermissionError: [WinError 5] Access is denied: '…/humblewood.git/objects/09/903581…'` —
    git writes its object files read-only, and `shutil.rmtree` refuses to unlink those on Windows.
  * the tree was also keyed by name (`/tmp/p5`), so a previous run's leftovers were in the way before
    the new run started.

`fresh_root()` asks the platform where its temp space is, and `remove_tree()` survives a denied
unlink by opening the path and retrying once — which is the same repair for both shapes (a read-only
file on Windows, a read-only directory on POSIX).
"""
from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile

__all__ = ["fresh_root", "remove_tree"]


def _rescue(path: pathlib.Path) -> None:
    """Open a path rmtree was refused access to: the file itself, then its parent directory."""
    for p in (path, path.parent):
        try:
            os.chmod(p, 0o700)
        except OSError:
            pass


def remove_tree(path: pathlib.Path) -> None:
    """Remove a directory tree, tolerating entries whose unlink was denied.

    A rehearsal that cannot clean up after itself is worse than a slow one: on the host,
    `shutil.rmtree` died on git's read-only object files and the rehearsal exited 1 for a reason that
    had nothing to do with the code under rehearsal.
    """
    if not path.exists():
        return
    if sys.version_info >= (3, 12):
        def onexc(func, failed_path, exc):  # noqa: ANN401 - stdlib callback signature
            _rescue_unlink(func, failed_path)
        shutil.rmtree(path, onexc=onexc)
    else:  # pragma: no cover - the dev env is 3.12; kept so 3.10/3.11 still run a rehearsal
        def onerror(func, failed_path, exc_info):  # noqa: ANN401
            _rescue_unlink(func, failed_path)
        shutil.rmtree(path, onerror=onerror)


def _rescue_unlink(func, failed_path: str) -> None:  # noqa: ANN401
    """Open a path rmtree was refused access to (the file, then its directory) and retry that one
    removal. Only for the removal calls: `shutil` also reports `os.close`/`os.lstat` failures through
    the same hook, and re-calling those with a path would be a TypeError, not a repair."""
    if func not in (os.unlink, os.rmdir):
        return
    _rescue(pathlib.Path(failed_path))
    try:
        func(failed_path)
    except OSError:
        # Still refused. rmtree does not raise for a hook that returns, so the caller's own check
        # (fresh_root refuses to run on a folder it could not clear) is what catches this.
        pass


def fresh_root(prefix: str, env_var: str = "") -> pathlib.Path:
    """A scratch tree for one rehearsal run, in the place THIS platform calls temp.

    `env_var` (e.g. `QA_REHEARSAL_ROOT`) overrides it, because a person re-running a rehearsal wants
    to open the folder afterwards. The path is keyed by PID so two runs never share a workspace, and
    it is never inside the repo — a rehearsal writing next to the code it rehearses is a different
    accident waiting to happen.
    """
    override = os.environ.get(env_var, "") if env_var else ""
    root = pathlib.Path(override) if override \
        else pathlib.Path(tempfile.gettempdir()) / f"{prefix}-{os.getpid()}"
    remove_tree(root)
    if root.exists() and any(root.iterdir()):
        # `shutil.rmtree` with an onexc callback does not raise; neither does this helper. If the
        # folder is still holding files, saying so here is the difference between a rehearsal that
        # fails visibly and one that reads the PREVIOUS run's fixtures and passes.
        raise RuntimeError(
            f"the scratch dir {root} could not be cleared — a rehearsal must not run on "
            f"another run's fixtures")
    root.mkdir(parents=True, exist_ok=True)
    return root
