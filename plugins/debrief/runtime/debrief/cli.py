"""The command line.

    debrief report [SESSION | --last] [--out DIR] [--expect-agent NAME] [--no-redact]
                   [--projects-dir DIR] [--codex-dir DIR]
    debrief hook --harness claude|codex        (run by the harness; reads the event as JSON on stdin)

Exit codes: 0 the report was written (its path is printed), 1 the report could not
be built (a file could not be read or written, or the builder failed), 2 bad usage,
3 the session was not found or the reference matches more than one.

Whatever goes wrong, what comes out is one line on stderr and an exit code, never a
traceback: the command is run unattended, many sessions in a row.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

from . import __version__, baseline
from .adapters import AmbiguousSession, SessionNotFound, find_session, load, newest_session_for_cwd
from .analyze import scope_stats, short_name, timeline
from .cost import PriceTableError, load_prices
from .flags import collect, verdict
from .mark import is_marked
from .model import Trace
from .redact import redact_trace
from .render import render_report

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NOT_FOUND = 0, 1, 2, 3
SCHEMA = 1         # of the .trace.json file; raise it when a reader of older files would go wrong
AGENTS_NAMED = 3   # agents spelled out in a file name before "plus-N"
SLUG_MAX = 60
_SESSION_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z", re.I)
ID_SIZES = (5, 8, 12)  # characters of the session id in a file name: the first, unless another session holds that name


def agent_slug(names: Iterable[str]) -> str:
    """The agents of a session as part of a file name: `findings-browser_troubleshooting`, `a_b_c_plus-2`."""
    seen: List[str] = []
    for name in names:
        safe = re.sub(r"-{2,}", "-", re.sub(r"[^A-Za-z0-9._-]", "-", short_name(str(name or "")))).strip("-")
        if safe and safe not in seen:
            seen.append(safe)
    slug = "_".join(seen[:AGENTS_NAMED])
    if len(seen) > AGENTS_NAMED:
        slug += "_plus-%d" % (len(seen) - AGENTS_NAMED)
    return slug[:SLUG_MAX].rstrip("-_.")


def _day(trace: Trace) -> str:
    """The day the session started, in local time; for a session with no times, the day its file was written."""
    when = trace.started
    if when is None and trace.source_path:
        try:
            when = Path(trace.source_path).stat().st_mtime
        except OSError:
            when = None
    return datetime.fromtimestamp(when).strftime("%Y-%m-%d") if when is not None else "undated"


def _held_by_another(record: Path, trace: Trace) -> bool:
    """Whether the trace file at `record` was written for a session other than this one."""
    try:
        with open(str(record), "r", encoding="utf-8") as f:
            held = json.load(f)
    except (OSError, ValueError, RecursionError):
        return False  # nothing there, or nothing that says whose it is
    if not isinstance(held, dict) or "session_id" not in held:
        return False
    theirs = str(held.get("session_id") or "")
    if theirs != trace.session_id:
        return True
    # A session id names one session wherever its transcript is copied to. A name somebody
    # gave a file says less: two folders can each hold a "notes".
    return not _SESSION_ID.match(theirs) and str(held.get("source_path") or "") != trace.source_path


def report_paths(trace: Trace, out: Optional[Path]) -> Tuple[Path, Path]:
    """(the report, its trace file): `<out>/<YYYY-MM-DD>/<harness>-<agents>-<sid5>.html` and `.trace.json`.

    Without `out`, reports go to `results/` in the session's working directory, or
    in the current directory when that one is gone. When another session's report
    already has the name, more of the id goes into it, so neither replaces the other.
    Building the same session again replaces its own report.
    """
    if out is None:
        home = Path(trace.cwd) if trace.cwd else None
        out = (home if home is not None and home.is_dir() else Path.cwd()) / "results"
    agents = ([trace.main_agent] if trace.main_agent else []) + \
        [actor.name for actor in trace.actors.values() if actor.kind != "main"]
    sid = re.sub(r"[^A-Za-z0-9]", "", trace.session_id or Path(trace.source_path).stem) or "nosid"
    harness = re.sub(r"[^a-z0-9]", "", trace.harness.lower()) or "session"
    folder = Path(out) / _day(trace)
    tails = list(dict.fromkeys([sid[-size:] for size in ID_SIZES] + [sid]))
    for tail in tails + ["%s-%d" % (sid[-ID_SIZES[0]:], n) for n in range(2, 100)]:
        name = "-".join(part for part in (harness, agent_slug(agents), tail) if part)
        record = folder / (name + ".trace.json")
        if not _held_by_another(record, trace):
            break
    return folder / (name + ".html"), record


def _write(path: Path, data: bytes) -> None:
    """All of the file or none of it: written beside its place, then moved into it."""
    tmp = path.with_name(".%s.%d.tmp" % (path.name, os.getpid()))
    try:
        with open(str(tmp), "wb") as f:
            f.write(data)
        os.replace(str(tmp), str(path))
    except BaseException:
        try:
            os.unlink(str(tmp))
        except OSError:
            pass
        raise


def write_report(trace: Trace, out: Optional[Path] = None, expect_agent: Optional[str] = None,
                 redact: bool = True) -> Tuple[Path, Path]:
    """Write the report and the trace file for a loaded session. Returns their paths."""
    baseline.apply(trace)
    redactions = redact_trace(trace) if redact else None
    prices = load_prices()
    signals = collect(trace, expect_agent)
    page = render_report(trace, scope_stats(trace, prices), timeline(trace), signals, verdict(signals), prices, redactions)
    html_path, record_path = report_paths(trace, out)
    record = trace.to_dict()
    record["debrief"] = {"version": __version__, "schema": SCHEMA, "expect_agent": expect_agent or None,
                         "redacted": redact, "redactions": redactions}
    html_path.parent.mkdir(parents=True, exist_ok=True)
    # Tool output cut in the middle of a character can hold half of one. JSON escapes it; the page shows "?".
    _write(record_path, json.dumps(record).encode("ascii"))
    _write(html_path, page.encode("utf-8", "replace"))
    return html_path, record_path


def build(transcript: Path, out: Optional[Path] = None, expect_agent: Optional[str] = None,
          redact: bool = True) -> Tuple[Path, Path]:
    """Read one transcript and write its report. Returns (report, trace file)."""
    return write_report(load(Path(transcript)), out, expect_agent, redact)


def _say(message: str) -> None:
    sys.stderr.write("debrief: %s\n" % message)


class _NoSuchFolder(ValueError):
    pass


def _folder(named: Optional[str]) -> Optional[Path]:
    """A folder given on the command line, with a leading `~` filled in."""
    if not named:
        return None
    try:
        return Path(named).expanduser()
    except RuntimeError:
        raise _NoSuchFolder("%s is under the home folder of a user who does not exist" % named)


def _fault(err: BaseException) -> str:
    """One line for a failure nobody planned for: what it was, and where in the code it was raised."""
    frames = traceback.extract_tb(err.__traceback__)
    place = " (%s:%s)" % (Path(frames[-1].filename).name, frames[-1].lineno) if frames else ""
    return "%s: %s%s" % (type(err).__name__, " ".join(str(err).split()), place)


def _settle(path: Path, quiet: float, limit: float = 30.0) -> None:
    """Wait until nothing has written to the transcript for `quiet` seconds, or `limit` has passed.

    A build started as a session ends can otherwise read the transcript before its last rows land.
    """
    deadline = time.time() + limit
    while time.time() < deadline:
        try:
            age = time.time() - path.stat().st_mtime
        except OSError:
            return
        if age >= quiet:
            return
        time.sleep(min(max(quiet - age, 0.05), 0.5))


def _hook(args: argparse.Namespace) -> int:
    """Run by the harness when a session ends (Claude Code) or a turn does (Codex).

    Starts the report for a session that asked for one and returns at once; the build
    runs by itself, after the harness has gone. A session that did not load the skill
    is left alone unless DEBRIEF_ALWAYS is set. Nothing here may fail the session, so
    the exit code is always 0 and nothing is printed.
    """
    try:
        event = json.loads(sys.stdin.read() or "null")
        if not isinstance(event, dict):
            return EXIT_OK
        named = event.get("transcript_path") or event.get("rollout_path")
        if not isinstance(named, str) or not named:
            return EXIT_OK
        transcript = Path(named).expanduser()
        if not transcript.is_file():
            return EXIT_OK
        if os.environ.get("DEBRIEF_ALWAYS", "") in ("", "0") and not is_marked(transcript):
            return EXIT_OK
        cwd = event.get("cwd") if isinstance(event.get("cwd"), str) else ""
        out = os.environ.get("DEBRIEF_OUT", "")
        folder = Path(out).expanduser() if out else (Path(cwd) if cwd and Path(cwd).is_dir() else Path.cwd()) / "results"
        tail = re.sub(r"[^A-Za-z0-9]", "", transcript.stem)[-ID_SIZES[0]:] or "nosid"
        _detach([sys.executable, str(Path(__file__).resolve().parent), "report", str(transcript),
                 "--out", str(folder), "--settle", "1"], folder / ".debrief" / (tail + ".log"))
    except Exception:  # noqa: BLE001 - a hook that raises would be shown to the user as a failed session
        pass
    return EXIT_OK


def _detach(command: List[str], log: Path) -> None:
    """Start `command` so that it outlives this process and the harness that ran it.

    What it prints goes to `log`: the path of the report, or the one line that says why there is none.
    """
    sink: Any = subprocess.DEVNULL
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        sink = open(str(log), "wb")
    except OSError:
        pass
    try:
        if not hasattr(os, "fork"):
            subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT, close_fds=True)
            return
        # Fork twice: the builder becomes the child of a process that is already gone, so it
        # belongs to no session the harness can end and leaves nothing behind for anyone to reap.
        middle = os.fork()
        if middle == 0:
            try:
                os.setsid()
                subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT,
                                 close_fds=True)
            finally:
                os._exit(0)
        os.waitpid(middle, 0)
    finally:
        if sink is not subprocess.DEVNULL:
            sink.close()


def _report(args: argparse.Namespace) -> int:
    if bool(args.session) == bool(args.last):
        _say("report needs one session: an id, part of an id or a transcript path, or --last for the newest "
             "session started in this directory")
        return EXIT_USAGE
    path: Optional[Path] = None
    try:
        projects, sessions, out = _folder(args.projects_dir), _folder(args.codex_dir), _folder(args.out)
        try:
            path = (newest_session_for_cwd(os.getcwd(), projects, sessions) if args.last
                    else find_session(args.session, projects, sessions))
        except AmbiguousSession as err:
            _say("%s. Give more of the id, or one of these paths:" % err)
            for match in err.matches:
                sys.stderr.write("  %s\n" % match)
            return EXIT_NOT_FOUND
        except SessionNotFound as err:
            _say(str(err))
            return EXIT_NOT_FOUND
        if args.settle > 0:
            _settle(path, args.settle)
        try:
            trace = load(path)
        except OSError as err:
            _say("could not read %s: %s" % (path, err))
            return EXIT_FAILED
        try:
            html_path, _ = write_report(trace, out, args.expect_agent, not args.no_redact)
        except OSError as err:
            _say("could not write the report: %s" % err)
            return EXIT_FAILED
    except (PriceTableError, _NoSuchFolder) as err:
        _say(str(err))
        return EXIT_FAILED
    except Exception as err:  # noqa: BLE001 - the last resort: one line and an exit code, whatever it was
        _say("could not build the report%s: %s" % (" for %s" % path if path else "", _fault(err)))
        return EXIT_FAILED
    sys.stdout.write("%s\n" % html_path)
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="debrief", description="Turn a finished agent session into one HTML report you can skim.")
    parser.add_argument("--version", action="version", version="debrief " + __version__)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    report = commands.add_parser(
        "report", help="write the report for one session",
        description="Write the report for one session and print where it went.")
    report.add_argument("session", nargs="?", metavar="SESSION",
                        help="a session id, any part of one that is unique, or the path to a transcript")
    report.add_argument("--last", action="store_true", help="the newest session started in this directory")
    report.add_argument("--out", metavar="DIR",
                        help="where reports go (default: results/ in the session's working directory)")
    report.add_argument("--expect-agent", metavar="NAME", help="flag the report when this agent was never invoked")
    report.add_argument("--no-redact", action="store_true", help="leave secret-looking values as they are")
    report.add_argument("--projects-dir", metavar="DIR",
                        help="where Claude Code keeps transcripts (default: ~/.claude/projects)")
    report.add_argument("--codex-dir", metavar="DIR",
                        help="where Codex keeps sessions (default: $CODEX_HOME/sessions or ~/.codex/sessions)")
    report.add_argument("--settle", metavar="SECONDS", type=float, default=0.0,
                        help="first wait until the transcript has not been written to for this long")
    hook = commands.add_parser(
        "hook", help="start the report for a session that asked for one (run by the harness)",
        description="Reads a session-end event as JSON on stdin and, when the session loaded the debrief "
                    "skill or DEBRIEF_ALWAYS is set, starts its report in the background. Always exits 0.")
    hook.add_argument("--harness", choices=("claude", "codex"), default="claude", help="which harness sent the event")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:  # argparse has already printed the help or the complaint
        return stop.code if isinstance(stop.code, int) else EXIT_USAGE if stop.code else EXIT_OK
    if args.command == "hook":
        return _hook(args)
    if args.command != "report":
        parser.print_usage(sys.stderr)
        return EXIT_USAGE
    return _report(args)
