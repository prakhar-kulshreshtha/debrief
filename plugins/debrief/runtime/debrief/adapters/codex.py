"""Reads a Codex CLI session (a "rollout") into a Trace.

Where Codex keeps things, as of CLI 0.149:

- One file per thread: `~/.codex/sessions/YYYY/MM/DD/rollout-<time>-<thread id>.jsonl`,
  later compressed to `.jsonl.zst`. Every line is `{timestamp, type, payload, ordinal}`.
- A sub-agent is a thread of its own, in its own file. The parent records an
  `item_completed` event naming the child's thread id and the call that started it.
- Tool calls come in three shapes: `function_call` (arguments as a JSON string),
  `custom_tool_call` (a script or a patch as plain text) and `tool_search_call`.
  Each has an `_output` row with the same `call_id`.
- Tokens are in `token_count` events: the last request's usage beside a running total.
  The same event is repeated when nothing was spent, so a request is counted only when
  the total moves. `input_tokens` includes the cached part.
- What agents say to each other is encrypted on disk, so a sub-agent's task is not readable.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..mark import answer
from ..model import Actor, ApiCall, Step, Trace, Turn, Usage, parse_ts
from .claude import SAID_CAP, TITLE_CAP, AmbiguousSession, SessionNotFound, _cap, _int, _tail

ENCRYPTED = "(encrypted by Codex)"
INTERRUPTED = "[Request interrupted by user]"
# User-role messages the harness writes itself. Anything else a user-role message holds is a prompt.
_HARNESS_TAGS = ("environment_context", "recommended_plugins", "skill", "turn_aborted", "user_instructions",
                 "subagent_notification")
_SHELL_COMMAND = re.compile(r"<command>\s*(.*?)\s*</command>", re.S)
_EXEC_CALL = re.compile(r"\bexec_command\s*\(")
_CMD = re.compile(r"""["']?\bcmd["']?\s*:\s*("(?:[^"\\\n]|\\.){0,20000}"|'(?:[^'\\\n]|\\.){0,20000}'|`(?:[^`\\]|\\.){0,20000}`)""")
_PATCH_FILE = re.compile(r"\*\*\* (?:Update|Add|Delete) File: ([^\\\n\"'`]{1,400})")
_EXIT_CODE = re.compile(r"^Process exited with code (-?\d+)", re.M)
_THREAD_ID = re.compile(r"[0-9A-Za-z-]{8,64}\Z")
_ROLLOUT_ID = re.compile(r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(?:\.jsonl)?(?:\.zst)?\Z", re.I)
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}


# -- reading the file ----------------------------------------------------------------------

def _bytes(path: Path) -> bytes:
    if not path.name.endswith(".zst"):
        return path.read_bytes()
    try:
        import zstandard  # type: ignore  # not required: used when it happens to be installed
        with path.open("rb") as f:
            return zstandard.ZstdDecompressor().stream_reader(f).read()
    except ImportError:
        pass
    try:
        from compression import zstd  # type: ignore  # Python 3.14 and later
        return zstd.decompress(path.read_bytes())
    except ImportError:
        pass
    try:
        done = subprocess.run(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        raise OSError("%s is compressed, and reading it needs Python 3.14, the zstandard module or the zstd program" % path)
    if done.returncode != 0:
        raise OSError("zstd could not read %s" % path)
    return done.stdout


def read_rows(path: Path) -> Tuple[List[Dict[str, Any]], int, bool]:
    """(rows, lines that could not be read, whether the last line is one of them)."""
    rows: List[Dict[str, Any]] = []
    unreadable, cut_off = 0, False
    for line in _bytes(path).decode("utf-8", errors="replace").split("\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            unreadable += 1
            cut_off = True
            continue
        cut_off = False
        if isinstance(row, dict):
            rows.append(row)
        else:
            unreadable += 1
    return rows, unreadable, cut_off


def is_rollout(path: Path) -> bool:
    """Whether this file is a Codex session, by its name or by how it opens."""
    name = Path(path).name
    if name.startswith("rollout-"):
        return True
    if name.endswith(".zst"):
        return False
    try:
        with open(str(path), "r", encoding="utf-8", errors="replace") as f:
            head = f.readline(4096)
    except OSError:
        return False
    return head.lstrip().startswith("{") and '"session_meta"' in head


# -- what a call holds -----------------------------------------------------------------------

def _payload_text(value: Any) -> str:
    """The text of a message or an output: a string, or blocks that each hold some."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(block.get("text") or "") for block in value if isinstance(block, dict) and block.get("text"))
    return "" if value is None else json.dumps(value)


def _js_string(literal: str) -> str:
    if literal[:1] == '"':
        try:
            return str(json.loads(literal))
        except ValueError:
            pass
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), literal[1:-1], flags=re.S)


def script_commands(script: str) -> List[str]:
    """The shell commands a code-mode script runs: the `cmd` of each `tools.exec_command({...})` in it."""
    found: List[str] = []
    starts = [m.end() for m in _EXEC_CALL.finditer(script)]
    for at, begin in enumerate(starts):
        end = starts[at + 1] if at + 1 < len(starts) else len(script)
        cmd = _CMD.search(script, begin, min(end, begin + 30000))
        if cmd:
            found.append(_js_string(cmd.group(1)))
    return found


def _tool(namespace: Any, name: str) -> str:
    if isinstance(namespace, str) and namespace.startswith("mcp__"):
        return "%s__%s" % (namespace, name.lstrip("_"))
    if isinstance(namespace, str) and namespace and namespace != "collaboration":
        return "%s.%s" % (namespace, name)
    return name


def _function_input(tool: str, raw: Any) -> Dict[str, Any]:
    try:
        given = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        given = None
    if not isinstance(given, dict):
        return {"arguments": raw} if raw not in (None, "") else {}
    if tool == "exec_command" and "cmd" in given:
        given = dict([("command", given["cmd"])] + [(k, v) for k, v in given.items() if k != "cmd"])
    if isinstance(given.get("message"), str) and given["message"].startswith("gAAAA"):
        given = dict(given, message=ENCRYPTED)
    return given


def _custom_input(name: str, text: str) -> Dict[str, Any]:
    files = list(dict.fromkeys(f.strip() for f in _PATCH_FILE.findall(text)))
    if name == "apply_patch":
        return {"patch": text, "files": files}
    if name == "exec":
        given: Dict[str, Any] = {"script": text, "commands": script_commands(text)}
        if files:
            given["files"] = files
        return given
    return {"input": text}


def _result(step: Step, text: str) -> str:
    """Take the harness's own header off an output, and note from it whether the call failed."""
    head, mark, body = text.partition("Output:\n")
    if not mark:
        if text.startswith("aborted by user"):
            step.is_error = step.interrupted = True
        elif step.tool == "spawn_agent" and not text.lstrip().startswith("{"):
            step.is_error = True  # a started agent is answered with a small JSON object; anything else is why it was not
        return text
    code = _EXIT_CODE.search(head)
    if step.tool == "exec_command" and code:
        if code.group(1) != "0":
            step.is_error = True
            return "Exit code %s\n%s" % (code.group(1), body)
        return body
    if head.startswith("Script failed"):
        step.is_error = True
        return body
    if head.startswith("Script completed"):
        return body
    return text  # still running, or a header this reader does not know: show it all


# -- one thread ------------------------------------------------------------------------------

class _Thread:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.meta: Dict[str, Any] = {}
        self.model = ""
        self.turns: List[Turn] = []
        self.steps: List[Step] = []
        self.calls: List[ApiCall] = []
        self.children: List[Tuple[str, str, str]] = []  # (the call that started it, its thread id, its path)
        self.first_ts: Optional[float] = None
        self.last_ts: Optional[float] = None
        self.final_text = ""
        self.earlier_text = ""
        self.unreadable = 0
        self.odd_rows = 0
        self.cut_off = False
        self.finished: Optional[bool] = None
        self._by_call: Dict[str, Step] = {}
        self._pending: List[str] = []
        self._turn = -1
        self._total: Optional[int] = None

    def read(self) -> "_Thread":
        rows, self.unreadable, self.cut_off = read_rows(self.path)
        for row in rows:
            try:
                self._row(row)
            except Exception:  # noqa: BLE001 - one row in a shape nobody foresaw must not cost the report
                self.odd_rows += 1
        return self

    def _row(self, row: Dict[str, Any]) -> None:
        ts = parse_ts(row.get("timestamp"))
        if ts is not None:
            self.first_ts = ts if self.first_ts is None else min(self.first_ts, ts)
            self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)
        payload = row.get("payload")
        if not isinstance(payload, dict):
            return
        kind, what = row.get("type"), payload.get("type")
        if kind == "session_meta":
            self.meta = self.meta or payload
        elif kind == "turn_context":
            self.model = str(payload.get("model") or self.model)
        elif kind == "response_item":
            self._item(what, payload, ts)
        elif kind == "event_msg":
            self._event(what, payload, ts)

    def _item(self, what: Any, payload: Dict[str, Any], ts: Optional[float]) -> None:
        if what == "message":
            text = _payload_text(payload.get("content"))
            if payload.get("role") == "user":
                self._user(text, ts)
            elif payload.get("role") == "assistant" and text.strip():
                if self.final_text:
                    self.earlier_text = self.final_text
                self.final_text = text.strip()
                self._pending.append(text.strip())
        elif what == "function_call":
            tool = _tool(payload.get("namespace"), payload["name"] + "")
            self._call(payload.get("call_id"), tool, _function_input(tool, payload.get("arguments")), ts)
        elif what == "custom_tool_call":
            name = payload["name"] + ""
            self._call(payload.get("call_id"), name, _custom_input(name, _payload_text(payload.get("input"))), ts)
        elif what == "tool_search_call":
            given = payload.get("arguments")
            self._call(payload.get("call_id"), "tool_search", given if isinstance(given, dict) else {}, ts)
        elif what in ("function_call_output", "custom_tool_call_output", "tool_search_output"):
            step = self._by_call.get(payload.get("call_id") if isinstance(payload.get("call_id"), str) else "")
            if step is None:
                return
            text = _result(step, _payload_text(payload.get("output") if "output" in payload else payload.get("tools")))
            step.result_bytes = len(text.encode("utf-8", errors="replace"))
            step.result_text, step.result_truncated = _cap(text)
            step.ended = ts

    def _call(self, call_id: Any, tool: str, given: Dict[str, Any], ts: Optional[float]) -> None:
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("a call with no id")
        step = Step(id="", tool_use_id=call_id, actor="", tool=tool, input=given, started=ts, turn=self._turn,
                    said_before=_tail("\n".join(self._pending), SAID_CAP))
        self._pending = []
        self.steps.append(step)
        self._by_call.setdefault(call_id, step)

    def _user(self, text: str, ts: Optional[float]) -> None:
        text = text.strip()
        tag = re.match(r"<([A-Za-z_][\w-]*)>", text)
        if not text or (tag and tag.group(1) in _HARNESS_TAGS):
            return
        kind = "prompt"
        if tag and tag.group(1) == "user_shell_command":
            command = _SHELL_COMMAND.search(text)
            kind, text = "bash", command.group(1) if command else text
        self._start_turn(kind, text, ts)

    def _start_turn(self, kind: str, text: str, ts: Optional[float]) -> None:
        self.turns.append(Turn(index=len(self.turns), prompt=text, kind=kind, ts=ts))
        self._turn = len(self.turns) - 1
        self._pending = []

    def _event(self, what: Any, payload: Dict[str, Any], ts: Optional[float]) -> None:
        if what == "token_count":
            info = payload.get("info")
            if not isinstance(info, dict):
                return
            total = _int(info["total_token_usage"].get("total_tokens"))
            if self._total is not None and total == self._total:
                return  # the same event again: nothing was spent since
            self._total = total
            last = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else info["total_token_usage"]
            cached, written = _int(last.get("cached_input_tokens")), _int(last.get("cache_write_input_tokens"))
            usage = Usage(input=max(0, _int(last.get("input_tokens")) - cached - written), output=_int(last.get("output_tokens")),
                          cache_read=cached, cache_write_5m=written)
            self.calls.append(ApiCall(id="request-%d" % (len(self.calls) + 1), model=self.model, ts=ts, usage=usage,
                                      stop_reason="tool_use"))
        elif what == "task_started":
            self.finished = False
        elif what == "task_complete":
            self.finished = True
            if self.calls:
                self.calls[-1].stop_reason = "end_turn"
            last = payload.get("last_agent_message")
            if isinstance(last, str) and last.strip() and not self.final_text:
                self.final_text = last.strip()
        elif what == "turn_aborted":
            self.finished = False
            self._start_turn("prompt", INTERRUPTED, ts)
        elif what == "item_completed":
            item = payload.get("item")
            if isinstance(item, dict) and item.get("type") == "SubAgentActivity" and item.get("kind") == "started":
                thread = item.get("agent_thread_id")
                if isinstance(thread, str) and _THREAD_ID.match(thread) and all(thread != c[1] for c in self.children):
                    self.children.append((str(item.get("id") or ""), thread, str(item.get("agent_path") or "")))

    def actor(self, key: str, kind: str, name: str) -> Actor:
        for n, step in enumerate(self.steps, 1):
            step.actor = key
            step.id = ("m%02d" if kind == "main" else key + ".%02d") % n
        models: List[str] = []
        for call in self.calls:
            if call.model and call.model not in models:
                models.append(call.model)
        return Actor(key=key, kind=kind, name=name, models=models, started=self.first_ts, ended=self.last_ts,
                     steps=self.steps, calls=self.calls, final_text=answer(self.final_text, self.earlier_text))

    def notes(self, prefix: str = "") -> List[str]:
        found = []
        if self.unreadable:
            found.append("%s%d unreadable line(s) skipped" % (prefix, self.unreadable))
        if self.odd_rows:
            found.append("%s%d row(s) in a shape this reader does not know were skipped" % (prefix, self.odd_rows))
        return found


# -- the whole session -----------------------------------------------------------------------

def sessions_dir(given: Optional[Path] = None) -> Path:
    if given is not None:
        return Path(given)
    home = os.environ.get("CODEX_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".codex") / "sessions"


def _sessions_root(path: Path) -> Path:
    """The folder that holds every rollout: sub-agents are filed by the day they started, not beside their parent."""
    for parent in path.resolve().parents:
        if parent.name == "sessions":
            return parent
    return path.resolve().parents[min(3, len(path.resolve().parents) - 1)]


def _rollouts(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("rollout-*") if p.name.endswith((".jsonl", ".jsonl.zst"))) if root.is_dir() else []


def _id_of(path: Path) -> str:
    found = _ROLLOUT_ID.search(path.name)
    return found.group(1) if found else path.name.split(".")[0]


def load(path: Path) -> Trace:
    path = Path(path)
    main = _Thread(path).read()
    actors: Dict[str, Actor] = {"main": main.actor("main", "main", "main")}
    notes = main.notes()
    root, files = _sessions_root(path), None
    queue: List[Tuple[_Thread, str]] = [(main, "main")]
    while queue:
        thread, key = queue.pop(0)
        for call_id, thread_id, agent_path in thread.children:
            label = agent_path.rstrip("/").rsplit("/", 1)[-1] or thread_id
            if files is None:
                files = _rollouts(root)
            where = next((p for p in files if _id_of(p) == thread_id and p.resolve() != path.resolve()), None)
            if where is None:
                notes.append("sub-agent %s: its rollout was not found (%s)" % (label, thread_id))
                continue
            child = _Thread(where).read()
            source = child.meta.get("source")
            spawn = (source.get("subagent") or {}).get("thread_spawn") if isinstance(source, dict) else None
            step = thread._by_call.get(call_id)
            name = str((spawn or {}).get("agent_role") or (step.input.get("agent_type") if step else "") or "agent")
            ckey = "a%d" % len(actors)
            actor = child.actor(ckey, "subagent", name)
            actor.description, actor.agent_id, actor.finished = label, thread_id, child.finished
            if step is not None:
                actor.parent, actor.parent_step, step.child_actor = key, step.id, ckey
            else:
                notes.append("sub-agent %s (%s) has no matching call in the transcript" % (name, thread_id))
            for inner in actor.steps:
                inner.turn = step.turn if step is not None else -1
            actors[ckey] = actor
            notes.extend(child.notes("sub-agent %s: " % name))
            queue.append((child, ckey))
    if len(actors) > 1:
        notes.append("Codex encrypts what agents say to each other, so what each sub-agent was asked is not shown")
    prompts = [t for t in main.turns if t.kind == "prompt" and t.prompt != INTERRUPTED]
    source = main.meta.get("source")
    git = main.meta.get("git") if isinstance(main.meta.get("git"), dict) else {}
    starts = [a.started for a in actors.values() if a.started is not None]
    ends = [a.ended for a in actors.values() if a.ended is not None]
    return Trace(
        harness="codex",
        session_id=str(main.meta.get("id") or main.meta.get("session_id") or _id_of(path)),
        title=" ".join(prompts[0].prompt.split())[:TITLE_CAP] if prompts else "",
        cwd=str(main.meta.get("cwd") or ""),
        git_branch=str(git.get("branch") or ""),
        version=str(main.meta.get("cli_version") or ""),
        entrypoint=source if isinstance(source, str) else "subagent" if source else "",
        started=min(starts) if starts else None,
        ended=max(ends) if ends else None,
        turns=main.turns,
        actors=actors,
        notes=notes,
        final_answer=actors["main"].final_text,
        source_path=str(path),
        truncated=main.cut_off,
    )


# -- finding a session on disk ---------------------------------------------------------------

def find_session(ref: str, given: Optional[Path] = None) -> Path:
    """A rollout by its thread id or by any part of one that is unique."""
    files = _rollouts(sessions_dir(given))
    for matches in ([p for p in files if _id_of(p) == ref], [p for p in files if ref and ref in _id_of(p)]):
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise AmbiguousSession(ref, matches)
    raise SessionNotFound("no session matches %r under %s" % (ref if len(ref) <= 80 else ref[:77] + "...", sessions_dir(given)))


def _started_in(path: Path) -> Tuple[str, bool]:
    """(the working directory the thread started in, whether it is a sub-agent's)."""
    try:
        rows, _, _ = read_rows(path) if path.name.endswith(".zst") else ([json.loads(path.open(encoding="utf-8", errors="replace").readline() or "{}")], 0, False)
    except (OSError, ValueError):
        return "", False
    for row in rows[:5]:
        payload = row.get("payload") if isinstance(row, dict) else None
        if isinstance(row, dict) and row.get("type") == "session_meta" and isinstance(payload, dict):
            return str(payload.get("cwd") or ""), isinstance(payload.get("source"), dict)
    return "", False


def newest_session_for_cwd(cwd: str, given: Optional[Path] = None) -> Path:
    """The most recently written session that was started in `cwd`. Sub-agent threads are not sessions."""
    wanted = cwd.rstrip("/") or "/"

    def modified(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    for path in sorted(_rollouts(sessions_dir(given)), key=modified, reverse=True):
        started, sub = _started_in(path)
        if not sub and (started.rstrip("/") or "/") == wanted:
            return path
    raise SessionNotFound("no session recorded in %s under %s" % (cwd, sessions_dir(given)))
