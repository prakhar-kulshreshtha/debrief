"""One reader per harness, and the one place that knows which to use."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..model import Trace
from . import claude, codex
from .claude import AmbiguousSession, SessionNotFound

__all__ = ["AmbiguousSession", "SessionNotFound", "find_session", "load", "newest_session_for_cwd"]


def load(path: Path) -> Trace:
    """Read a session, whichever harness wrote it."""
    path = Path(path)
    return codex.load(path) if codex.is_rollout(path) else claude.load(path)


def find_session(ref: str, projects_dir: Optional[Path] = None, codex_dir: Optional[Path] = None) -> Path:
    """A session by path, by id, or by any part of an id that is unique: Claude Code's first, then Codex's."""
    try:
        return claude.find_session(ref, projects_dir)
    except SessionNotFound as missing:
        try:
            return codex.find_session(ref, codex_dir)
        except SessionNotFound:
            raise SessionNotFound("%s or %s" % (missing, codex.sessions_dir(codex_dir)))


def newest_session_for_cwd(cwd: str, projects_dir: Optional[Path] = None, codex_dir: Optional[Path] = None) -> Path:
    """The most recently written session started in `cwd`, from either harness."""
    found = []
    for look, where in ((claude.newest_session_for_cwd, projects_dir), (codex.newest_session_for_cwd, codex_dir)):
        try:
            found.append(look(cwd, where))
        except SessionNotFound as missing:
            last = missing
    if not found:
        raise SessionNotFound("%s or %s" % (last, codex.sessions_dir(codex_dir)))

    def modified(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    return max(found, key=modified)
