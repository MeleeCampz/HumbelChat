"""Quality sweep P17 §3 — the temp-space helpers the offline rehearsals share.

What they replace was measured on the host on 2026-12-02, the first run of `scripts/host_gate.py`:
`rehearsals` came back FAIL with nothing but `exit 1` for four of the five scripts. Two POSIX
assumptions, both written in a Linux sandbox:

  * `qa_p5_session_rehearsal.py` worked under `/tmp/p5/install`. On Windows that is a folder at the
    root of the drive (`C:/tmp/p5/…`), and a normal user is not allowed to create one there.
  * `shutil.rmtree` of that tree then died with
    `PermissionError: [WinError 5] Access is denied: '…/humblewood.git/objects/09/903581…'` —
    git writes object files read-only and Windows will not unlink them.

Both reached the reader as "exit 1". A rehearsal that fails for a reason unrelated to the code under
rehearsal is worse than a missing check: it argues that the session layer is broken on Windows.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import _rehearsal_space as rt  # noqa: E402


class TestFreshRoot:
    def test_the_scratch_tree_lives_where_this_platform_keeps_temp(self):
        root = rt.fresh_root("qa_probe")
        try:
            assert root.is_dir()
            assert root.parent == pathlib.Path(tempfile.gettempdir())
            assert "qa_probe" in root.name
        finally:
            rt.remove_tree(root)

    def test_it_is_never_inside_the_repo(self):
        """A rehearsal that writes next to the code it rehearses can pass by leaving its own
        fixtures behind. The scratch space has to be somewhere else."""
        root = rt.fresh_root("qa_probe_never_in_repo")
        try:
            assert ROOT not in root.parents and root != ROOT
        finally:
            rt.remove_tree(root)

    def test_the_env_var_names_the_whole_scratch_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("QA_REHEARSAL_ROOT", str(tmp_path / "keep_me"))
        root = rt.fresh_root("qa_p5", "QA_REHEARSAL_ROOT")
        assert root == tmp_path / "keep_me" and root.is_dir()

    def test_a_previous_run_leftovers_are_removed_before_the_new_one_starts(self, tmp_path,
                                                                            monkeypatch):
        """`/tmp/p5` was keyed by name: yesterday's vault was still there when today's rehearsal
        began, and a check that reads the folder could pass on the wrong run's files."""
        monkeypatch.setenv("QA_REHEARSAL_ROOT", str(tmp_path / "again"))
        first = rt.fresh_root("qa_p5", "QA_REHEARSAL_ROOT")
        (first / "leftover.git").mkdir()
        (first / "leftover.git" / "HEAD").write_text("old run", encoding="utf-8")
        second = rt.fresh_root("qa_p5", "QA_REHEARSAL_ROOT")
        assert not (second / "leftover.git").exists()

    def test_two_runs_in_two_processes_do_not_share_a_tree(self):
        """The tree is keyed by PID, so a concurrent run cannot read another's fixtures. Spawned
        rather than asserted from a name: the property that matters is that two processes disagree."""
        code = ("import sys; sys.path.insert(0, %r); import _rehearsal_space as rt; "
                "print(rt.fresh_root('qa_probe_pid').name)" % str(ROOT / "scripts"))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=120)
        assert out.returncode == 0, out.err
        other = out.stdout.strip()
        assert other and other != f"qa_probe_pid-{os.getpid()}"


class TestRemoveTree:
    def test_a_denied_unlink_is_rescued_by_opening_the_path(self, tmp_path, monkeypatch):
        """The Windows shape is a read-only FILE (git objects, 0444) and the POSIX shape a
        read-only DIRECTORY. Both are the same repair: open the path, retry once — so the rescue has
        to name the file AND its parent, whichever one the OS refused to touch."""
        tree = tmp_path / "humblewood.git" / "objects" / "09"
        tree.mkdir(parents=True)
        blob = tree / "903581ad2d76b7db4dd2cf58d37ed7fe361772"
        blob.write_text("x", encoding="utf-8")
        if os.name == "nt":
            # Windows denies the unlink of a read-only FILE (git's 0444 objects); a directory's
            # mode bits do not deny anything there, so the POSIX shape below never refuses and
            # the rescue goes untested — which is how this test failed on the host (suite312b.log).
            blob.chmod(0o400)
        else:
            tree.chmod(0o500)  # r-x: listing allowed, unlink denied -> EACCES

        seen = []
        real_chmod = os.chmod

        def spy(path, mode):
            seen.append((pathlib.Path(path), mode))
            real_chmod(path, mode)

        monkeypatch.setattr(os, "chmod", spy)
        rt.remove_tree(tmp_path / "humblewood.git")
        assert not (tmp_path / "humblewood.git").exists()
        assert blob in [p for p, _ in seen], "the rescue has to open the path rmtree was refused"
        assert blob.parent in [p for p, _ in seen], "…and the directory the unlink needed write to"

    def test_the_rescue_names_the_file_and_its_directory(self, tmp_path, monkeypatch):
        """The Windows half of the repair, measured directly: on Windows the refusal is a read-only
        FILE (git's 0444 objects) and the repair is to open that file; on POSIX it is the directory.
        `_rescue` has to name both, because the helper cannot know which one the OS refused."""
        tree = tmp_path / "tree"
        tree.mkdir()
        blob = tree / "obj"
        blob.write_text("x", encoding="utf-8")
        blob.chmod(0o444)
        seen = []
        real_chmod = os.chmod

        def spy(path, mode):
            seen.append((pathlib.Path(path), mode))
            real_chmod(path, mode)

        monkeypatch.setattr(os, "chmod", spy)
        rt._rescue(blob)
        assert [p for p, _ in seen] == [blob, blob.parent]
        assert {m for _, m in seen} == {0o700}

    def test_a_path_that_is_not_there_is_not_an_error(self, tmp_path):
        rt.remove_tree(tmp_path / "never-existed")

    def test_a_scratch_dir_that_cannot_be_cleared_stops_the_run(self, tmp_path, monkeypatch):
        """`shutil.rmtree` with an `onexc` callback does not raise, and neither does this helper — so
        the check has to be made here. A rehearsal whose cleanup failed would otherwise read THIS
        folder full of the previous run's vault and report checks passing."""
        monkeypatch.setenv("QA_REHEARSAL_ROOT", str(tmp_path / "stuck"))
        (tmp_path / "stuck" / "humblewood.git").mkdir(parents=True)
        (tmp_path / "stuck" / "humblewood.git" / "HEAD").write_text("old run", encoding="utf-8")
        monkeypatch.setattr(rt, "remove_tree", lambda path: None)
        with pytest.raises(RuntimeError, match="could not be cleared"):
            rt.fresh_root("qa_p5", "QA_REHEARSAL_ROOT")


class TestTheRehearsalsUseTheHelper:
    @pytest.mark.parametrize("rel", [
        "scripts/qa_p5_session_rehearsal.py",
        "scripts/qa_p6_kb_index_rehearsal.py",
        "scripts/qa_p8_items_rehearsal.py",
        "scripts/qa_p10_main_rehearsal.py",
        "scripts/qa_p11_image_rehearsal.py",
    ])
    def test_no_rehearsal_hard_codes_a_posix_temp_path(self, rel):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert '"/tmp' not in src and "'/tmp" not in src, \
            f"{rel} still assumes /tmp — on Windows that is a drive root"

    def test_the_two_that_needed_it_import_it(self):
        for rel in ("scripts/qa_p5_session_rehearsal.py", "scripts/qa_p10_main_rehearsal.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            assert "from _rehearsal_space import fresh_root" in src, rel

    def test_the_helper_says_who_imports_it(self):
        """scripts/_rehearsal_space.py is not run by hand (the rehearsal scripts import it), so the
        only thing keeping it alive is its header: without the reason, the next reader deletes it."""
        src = (ROOT / "scripts" / "_rehearsal_space.py").read_text(encoding="utf-8")
        assert "WinError 5" in src and "qa_p5_session_rehearsal.py" in src


class TestTheHookEdges:
    """`shutil` calls the same hook for failures that are not removals, and the helper has to tell
    them apart: re-running `os.close` with a path is a TypeError, not a repair."""

    def test_a_path_that_cannot_be_opened_is_still_attempted(self, tmp_path, monkeypatch):
        def refuse(path, mode):
            raise PermissionError(13, "not ours", str(path))

        monkeypatch.setattr(os, "chmod", refuse)
        rt._rescue(tmp_path / "objects" / "09")   # must not raise out of a cleanup hook

    def test_a_non_removal_failure_is_not_treated_as_a_removal(self, tmp_path, monkeypatch):
        touched = []
        monkeypatch.setattr(os, "chmod", lambda p, m: touched.append(("chmod", p)))
        monkeypatch.setattr(os, "unlink", lambda p, **kw: touched.append(("unlink", p)))
        rt._rescue_unlink(os.close, str(tmp_path / "fd"))
        assert touched == [], "an os.close failure is not a file to open and unlink"

    def test_a_retry_that_is_refused_again_does_not_raise(self, tmp_path):
        """The second refusal is not the hook's problem to solve — but it must not turn a cleanup
        into a crash on the way out. `fresh_root`'s own check is what reports it."""
        rt._rescue_unlink(os.unlink, str(tmp_path / "not-there"))
        rt._rescue_unlink(os.rmdir, str(tmp_path / "not-there-either"))
