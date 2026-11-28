"""Git helpers: clean-tree guard and full commit hash."""
from __future__ import annotations

import os
import shutil
import subprocess

# Common install locations, used as a fallback when git is not on PATH
# (e.g. Git for Windows installed per-machine without a fresh login shell).
_GIT_FALLBACKS = [
    r"C:\Program Files\Git\cmd\git.exe",
    r"C:\Program Files\Git\bin\git.exe",
    r"C:\Program Files (x86)\Git\cmd\git.exe",
]


def _git() -> str:
    found = shutil.which("git")
    if found:
        return found
    for candidate in _GIT_FALLBACKS:
        if os.path.exists(candidate):
            return candidate
    return "git"


def _run(args) -> subprocess.CompletedProcess:
    return subprocess.run([_git(), *args], capture_output=True, text=True)


def git_porcelain() -> str:
    return _run(["status", "--porcelain"]).stdout.strip()


def require_clean_tree(allow_dirty: bool = False) -> str:
    """Abort if the working tree has uncommitted (non-ignored) changes."""
    dirty = git_porcelain()
    if dirty and not allow_dirty:
        raise SystemExit(
            "Есть незакоммиченные изменения — итоговый запуск невозможен:\n" + dirty
        )
    return dirty


def git_commit() -> str:
    return _run(["rev-parse", "HEAD"]).stdout.strip()
