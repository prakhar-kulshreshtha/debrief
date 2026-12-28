"""Reads a Claude Code session from disk into a Trace.

A session is `<projects>/<project>/<session id>.jsonl`, one JSON object per line.
Three facts about that file shape everything below:

* One assistant message is written as several rows, one per content block. Every
  row repeats the same `message.id` and the same `usage`, so tokens are counted
  once per id and content is gathered across the rows.
* A tool call's result arrives later, in a `user` row holding a `tool_result`
  block with the matching `tool_use_id`.
* Rows this reader does not know are skipped. A transcript that is still being
  written, or was cut short, still loads.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..mark import answer
from ..model import Actor, ApiCall, Step, Trace, Turn, Usage, parse_ts

RESULT_CAP = 16000
RESULT_HEAD = 12000
RESULT_TAIL = 4000
SAID_CAP = 600
TITLE_CAP = 80
ERROR_TEXT_CAP = 300

SYNTHETIC_MODEL = "<synthetic>"
# Request bookkeeping rows are most of a transcript's bytes and hold nothing a report uses.
_NOT_NEEDED = ('{"type":"api-request',)
_NEVER_A_PROMPT = ("<local-command-", "<system-reminder", "<bash-stdout", "<bash-stderr")
_COMMAND_START = ("<command-name>", "<command-message>")
_ORIGIN_KINDS = {"human": "prompt", "task-notification": "notification", "peer": "peer"}
_COMMAND_NAME = re.compile(r"<command-name>(.*?)</command-name>", re.S)
_COMMAND_ARGS = re.compile(r"<command-args>(.*?)</command-args>", re.S)
_BASH_INPUT = re.compile(r"<bash-input>(.*?)</bash-input>", re.S)
_SUMMARY = re.compile(r"<summary>(.*?)</summary>", re.S)
_PERSISTED = "<persisted-output>"
_SAVED_TO = re.compile(r"Full output saved to:[ \t]*(\S[^\n]*)")


def _number(v: Any) -> Optional[float]:
    """A finite number, else None. JSON as Python reads it allows NaN and 1e400."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _int(v: Any) -> int:
    return 0 if _number(v) is None else int(v)


def _usage(u: Any) -> Usage:
    if not isinstance(u, dict):
        return Usage()
    split = u.get("cache_creation")
    if isinstance(split, dict) and ("ephemeral_5m_input_tokens" in split or "ephemeral_1h_input_tokens" in split):
        w5, w1h = _int(split.get("ephemeral_5m_input_tokens")), _int(split.get("ephemeral_1h_input_tokens"))
    else:
        w5, w1h = _int(u.get("cache_creation_input_tokens")), 0
    server = u.get("server_tool_use")
    return Usage(
        input=_int(u.get("input_tokens")),
        output=_int(u.get("output_tokens")),
        cache_write_5m=w5,
        cache_write_1h=w1h,
        cache_read=_int(u.get("cache_read_input_tokens")),
        web_search=_int(server.get("web_search_requests")) if isinstance(server, dict) else 0,
    )


def _blocks_text(content: Any) -> str:
    """The text of a message or a tool result: a string, or a list of blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
        elif block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
        elif block.get("type") == "image":
            parts.append("[image]")
        elif block.get("type") == "tool_reference":
            parts.append("[tool reference: %s]" % (block.get("tool_name") or "?"))
        else:
            parts.append("[%s]" % (block.get("type") or "block"))
    return "\n".join(parts)


def _cap(text: str) -> Tuple[str, bool]:
    if len(text) <= RESULT_CAP:
        return text, False
    omitted = len(text) - RESULT_HEAD - RESULT_TAIL
    return text[:RESULT_HEAD] + "\n… [%d characters omitted] …\n" % omitted + text[-RESULT_TAIL:], True


def _tail(text: str, cap: int) -> str:
    """The last `cap` characters, starting at a whole word.

    Half a word at the cut is dropped. Half of a key would no longer look like a key to
    the redactor, and would be shown.
    """
    if len(text) <= cap:
        return text
    kept = text[-cap:]
    if not text[-cap - 1].isspace() and not kept[0].isspace():
        parts = kept.split(None, 1)
        kept = parts[1] if len(parts) == 2 else ""
    return "…" + kept.lstrip()


def _persisted_text(typed: Any, shown: str, tool_use_id: str, session_dir: Path) -> Optional[str]:
    """Full output the harness moved to a file because it was too big for the row.

    The row names the file in `persistedOutputPath`. Sub-agent rows have no such
    field: there the file is named only in the text shown to the model, and is
    called after the call's id.

    Only the file's name is taken from the transcript. It is looked up in this
    session's own `tool-results` folder, so a transcript can never point the
    report at some other file, and a session folder that was moved still works.
    """
    names = []
    named = typed.get("persistedOutputPath") if isinstance(typed, dict) else None
    if isinstance(named, str) and named:
        names.append(named)
    elif shown.lstrip().startswith(_PERSISTED):
        said = _SAVED_TO.search(shown)
        names.extend([said.group(1).strip()] if said else [])
        names.extend([tool_use_id + ".txt"] if tool_use_id else [])
    for name in names:
        candidate = session_dir / "tool-results" / Path(name).name
        try:
            if candidate.is_file() and not candidate.is_symlink():
                return candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    return None


def _turn_of(row: Dict[str, Any], text: str) -> Optional[Tuple[str, str]]:
    """(kind, readable prompt) when this user row starts a turn, else None."""
    if row.get("isCompactSummary") or row.get("isVisibleInTranscriptOnly"):
        return None
    text = text.strip()
    if not text:
        return None
    origin = row.get("origin")
    if isinstance(origin, dict) and origin.get("kind"):
        kind = _ORIGIN_KINDS.get(origin["kind"], "notification")
    elif row.get("promptSource") == "sdk":
        kind = "prompt"
    elif row.get("isMeta") or text.startswith(_NEVER_A_PROMPT):
        return None
    elif text.startswith(_COMMAND_START):
        kind = "command"
    elif text.startswith("<task-notification"):
        kind = "notification"
    else:
        kind = "prompt"
    if kind == "prompt":
        if row.get("isMeta"):
            return None
        if text.startswith("<bash-input>"):
            kind = "bash"

    if kind == "bash":
        inner = _BASH_INPUT.search(text)
        text = inner.group(1).strip() if inner else text
    elif kind == "notification":
        summary = _SUMMARY.search(text)
        text = summary.group(1).strip() if summary else text
    elif kind in ("prompt", "command") and text.startswith(_COMMAND_START):
        name, args = _COMMAND_NAME.search(text), _COMMAND_ARGS.search(text)
        if name:
            text = (name.group(1).strip() + " " + (args.group(1).strip() if args else "")).strip()
    return kind, text


def _harness_cost(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    total = _number(row.get("totalCostUSD"))
    if total is None:
        return None
    models = {}
    recorded = row.get("modelUsage")
    for name, u in (recorded.items() if isinstance(recorded, dict) else []):
        if not isinstance(u, dict):
            continue
        w5, w1h = u.get("cacheCreationEphemeral5mInputTokens"), u.get("cacheCreationEphemeral1hInputTokens")
        if w5 is None and w1h is None:
            w5 = u.get("cacheCreationInputTokens")
        models[str(name)] = {
            "input": _int(u.get("inputTokens")),
            "output": _int(u.get("outputTokens")),
            "cache_read": _int(u.get("cacheReadInputTokens")),
            "cache_write_5m": _int(w5),
            "cache_write_1h": _int(w1h),
            "web_search": _int(u.get("webSearchRequests")),
            "cost_usd": _number(u.get("costUSD")),
        }
    api_ms, tool_ms = _number(row.get("totalAPIDuration")), _number(row.get("totalToolDuration"))
    return {
        "total_usd": total,
        "unknown_model_cost": bool(row.get("hasUnknownModelCost")),
        "api_ms": None if api_ms is None else int(api_ms),
        "tool_ms": None if tool_ms is None else int(tool_ms),
        "models": models,
    }


class _Thread:
    """One transcript file, read once: the main thread or one sub-agent."""

    def __init__(self, path: Path, session_dir: Path):
        self.path = path
        self.session_dir = session_dir
        self.calls: Dict[str, ApiCall] = {}
        self.steps: List[Step] = []
        self.turns: List[Turn] = []
        self.compactions: List[Dict[str, Any]] = []
        self.api_errors: List[Dict[str, Any]] = []
        self.fields: Dict[str, str] = {}
        self.custom_title = ""
        self.ai_title = ""
        self.main_agent = ""
        self.harness_cost: Optional[Dict[str, Any]] = None
        self.first_user_text = ""
        self.final_text = ""
        self.first_ts: Optional[float] = None
        self.last_ts: Optional[float] = None
        self.unreadable = 0
        self.odd_rows = 0
        self.orphan_results = 0
        self.cut_off = False
        self._by_tool_use: Dict[str, Step] = {}
        self._made_in: Dict[str, str] = {}  # tool_use id -> the id of the message that made the call
        self._final_from = ""
        self.earlier_text = ""  # the last thing said in a message before the one final_text is from
        self._started_at: Dict[str, float] = {}
        self._pending: List[str] = []
        self._said_in: Dict[str, str] = {}
        self._turn = -1

    # -- reading -------------------------------------------------------------

    def read(self) -> "_Thread":
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                if line.startswith(_NOT_NEEDED):
                    self.cut_off = not line.rstrip().endswith("}")
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    # Not a whole row. As the last line, it is where the process died mid-write.
                    self.unreadable += 1
                    self.cut_off = True
                    continue
                self.cut_off = False
                if not isinstance(row, dict):
                    self.unreadable += 1
                    continue
                try:
                    self._row(row)
                except Exception:  # noqa: BLE001 - one row in a shape nobody foresaw must not cost the report
                    self.odd_rows += 1
        for step in self.steps:
            if step.tool_use_id in self._started_at:
                step.started = self._started_at[step.tool_use_id]
        return self

    def _row(self, row: Dict[str, Any]) -> None:
        ts = parse_ts(row.get("timestamp"))
        if ts is not None:
            self.first_ts = ts if self.first_ts is None else min(self.first_ts, ts)
            self.last_ts = ts if self.last_ts is None else max(self.last_ts, ts)
        for name in ("cwd", "gitBranch", "version", "entrypoint"):
            if isinstance(row.get(name), str) and row[name]:
                self.fields[name] = row[name]
        kind = row.get("type")
        if kind == "assistant":
            self._assistant(row, ts)
        elif kind == "user":
            self._user(row, ts)
        elif kind == "system":
            self._system(row, ts)
        elif kind == "call-started":
            if isinstance(row.get("toolUseId"), str) and ts is not None:
                self._started_at[row["toolUseId"]] = ts
        elif kind == "custom-title":
            self.custom_title = str(row.get("customTitle") or "") or self.custom_title
        elif kind == "ai-title":
            self.ai_title = str(row.get("aiTitle") or "") or self.ai_title
        elif kind == "agent-setting":
            self.main_agent = str(row.get("agentSetting") or "") or self.main_agent
        elif kind == "cost-state":
            cost = _harness_cost(row)
            if cost and (self.harness_cost is None or cost["total_usd"] >= self.harness_cost["total_usd"]):
                self.harness_cost = cost
        # Everything else is left unread, `session-owner` (account ids) included.

    def _assistant(self, row: Dict[str, Any], ts: Optional[float]) -> None:
        message = row.get("message")
        if not isinstance(message, dict):
            return
        msg_id = str(message.get("id") or row.get("uuid") or "")
        model = str(message.get("model") or "")
        content = message.get("content") if isinstance(message.get("content"), list) else []
        if model == SYNTHETIC_MODEL or row.get("isApiErrorMessage"):
            # Written by the harness when a request failed. It is not a model call,
            # and its text is not something the model said.
            self.api_errors.append({"ts": ts, "error": str(row.get("error") or ""),
                                    "text": _tail(_blocks_text(content).strip(), ERROR_TEXT_CAP)})
            return
        if msg_id not in self.calls:
            u = message.get("usage") if isinstance(message.get("usage"), dict) else {}
            self.calls[msg_id] = ApiCall(
                id=msg_id, model=model, ts=ts, usage=_usage(u),
                speed=str(u.get("speed") or "standard"),
                service_tier=str(u.get("service_tier") or "standard"),
                inference_geo=str(u.get("inference_geo") or ""),
                stop_reason=str(message.get("stop_reason") or ""),
            )
        elif not self.calls[msg_id].stop_reason:
            self.calls[msg_id].stop_reason = str(message.get("stop_reason") or "")

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                said = str(block.get("text") or "").strip()
                if said:
                    self._pending.append(said)
                    if msg_id != self._final_from and self.final_text:
                        self.earlier_text = self.final_text
                    self.final_text, self._final_from = said, msg_id
            elif block.get("type") == "tool_use":
                self._tool_use(block, msg_id, ts)

    def _tool_use(self, block: Dict[str, Any], msg_id: str, ts: Optional[float]) -> None:
        if self._pending or msg_id not in self._said_in:
            self._said_in[msg_id] = _tail("\n".join(self._pending), SAID_CAP)
            self._pending = []
        given = block.get("input")
        given = given if isinstance(given, dict) else {"value": given}
        described = given.get("description")
        step = Step(
            id="", tool_use_id=str(block.get("id") or ""), actor="", tool=str(block.get("name") or "?"),
            input=given, said_before=self._said_in[msg_id],
            recorded_purpose=described.strip() if isinstance(described, str) else "",
            started=ts, turn=self._turn,
        )
        self.steps.append(step)
        self._by_tool_use.setdefault(step.tool_use_id, step)
        self._made_in.setdefault(step.tool_use_id, msg_id)

    def _user(self, row: Dict[str, Any], ts: Optional[float]) -> None:
        message = row.get("message")
        if not isinstance(message, dict):
            return
        content = message.get("content")
        results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"] \
            if isinstance(content, list) else []
        if results:
            for block in results:
                self._result(row, block, ts)
            return
        text = _blocks_text(content)
        if isinstance(content, str) and not self.first_user_text and not row.get("isMeta"):
            self.first_user_text = content
        turn = _turn_of(row, text)
        if turn:
            self.turns.append(Turn(index=len(self.turns), prompt=turn[1], kind=turn[0], ts=ts))
            self._turn = len(self.turns) - 1
            self._pending = []  # what was said before this prompt is not the reason for what follows it

    def _result(self, row: Dict[str, Any], block: Dict[str, Any], ts: Optional[float]) -> None:
        step = self._by_tool_use.get(str(block.get("tool_use_id") or ""))
        if step is None:
            self.orphan_results += 1
            return
        if step.ended is not None:
            return
        text = _blocks_text(block.get("content"))
        typed = row.get("toolUseResult")
        full = _persisted_text(typed, text, step.tool_use_id, self.session_dir)
        text = text if full is None else full
        if isinstance(typed, dict):
            step.interrupted = bool(typed.get("interrupted"))
            step.background = bool(typed.get("backgroundTaskId")) or typed.get("isAsync") is True
        decision = row.get("permissionDecision")
        if isinstance(decision, dict):
            step.permission = str(decision.get("decision") or "")
            step.permission_reason = str(decision.get("reasonType") or "")
        step.is_error = bool(block.get("is_error"))
        step.result_bytes = len(text.encode("utf-8", errors="replace"))
        step.result_text, step.result_truncated = _cap(text)
        step.ended = ts

    def _system(self, row: Dict[str, Any], ts: Optional[float]) -> None:
        subtype = row.get("subtype")
        if subtype == "turn_duration" and self.turns:
            duration = _number(row.get("durationMs"))
            if duration is not None:
                self.turns[-1].duration_ms = int(duration)
        elif subtype == "compact_boundary":
            meta = row.get("compactMetadata") if isinstance(row.get("compactMetadata"), dict) else {}
            self.compactions.append({"ts": ts, "trigger": str(meta.get("trigger") or ""),
                                     "pre_tokens": meta.get("preTokens"), "post_tokens": meta.get("postTokens")})

    # -- result --------------------------------------------------------------

    def forget_quoted(self, tool_use_id: str) -> None:
        """Drop the parent's request when this thread opens by quoting it.

        A fork's transcript begins with a copy of the request that started it: the same
        message id, the same usage, the same calls. Read as the fork's own, the parent's
        tokens are counted twice and the fork's first step is the call that made it.
        """
        quoted = self._made_in.get(tool_use_id)
        if not quoted:
            return
        self.calls.pop(quoted, None)
        dropped = {s.tool_use_id for s in self.steps if self._made_in.get(s.tool_use_id) == quoted}
        self.steps = [s for s in self.steps if s.tool_use_id not in dropped]
        for gone in dropped:
            self._by_tool_use.pop(gone, None)
        if self._final_from == quoted:
            self.final_text = ""

    def actor(self, key: str, kind: str, name: str) -> Actor:
        for n, step in enumerate(self.steps, 1):
            step.actor = key
            step.id = ("m%02d" if kind == "main" else key + ".%02d") % n
        for error in self.api_errors:
            error["actor"] = key
        models: List[str] = []
        for call in self.calls.values():
            if call.model and call.model not in models:
                models.append(call.model)
        return Actor(key=key, kind=kind, name=name, models=models, started=self.first_ts, ended=self.last_ts,
                     steps=self.steps, calls=list(self.calls.values()),
                     final_text=answer(self.final_text, self.earlier_text))

    def notes(self, label: str = "") -> List[str]:
        prefix = label + ": " if label else ""
        found = []
        if self.unreadable:
            found.append("%s%d unreadable line(s) skipped" % (prefix, self.unreadable))
        if self.odd_rows:
            found.append("%s%d row(s) in a shape this reader does not know were skipped" % (prefix, self.odd_rows))
        if self.orphan_results:
            found.append("%s%d result(s) without a matching call" % (prefix, self.orphan_results))
        return found


def _title(thread: _Thread) -> str:
    if thread.custom_title or thread.ai_title:
        return thread.custom_title or thread.ai_title
    prompts = [t for t in thread.turns if t.kind == "prompt"] or thread.turns
    return " ".join(prompts[0].prompt.split())[:TITLE_CAP] if prompts else ""


def _meta(path: Path) -> Dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _subagents(session_dir: Path) -> List[Tuple[_Thread, str, Dict[str, Any]]]:
    """(thread, agent id, meta) for each sub-agent transcript, oldest first."""
    folder = session_dir / "subagents"
    found = []
    if folder.is_dir():
        for path in folder.rglob("agent-*.jsonl"):
            agent_id = path.stem[len("agent-"):]
            found.append((_Thread(path, session_dir).read(), agent_id, _meta(path.with_suffix(".meta.json"))))
    found.sort(key=lambda item: (item[0].first_ts is None, item[0].first_ts or 0.0, item[1]))
    return found


def _turn_through_parents(actor: Actor, actors: Dict[str, Actor], steps: Dict[str, Step]) -> int:
    """The turn of the main-thread call this sub-agent's work traces back to."""
    seen = set()
    while actor.parent_step and actor.key not in seen:
        seen.add(actor.key)
        step = steps[actor.parent_step]
        if step.actor == "main":
            return step.turn
        actor = actors[step.actor]
    return -1


def load(path: Path) -> Trace:
    """Read the session whose main transcript is `path`, sub-agents included."""
    path = Path(path)
    session_dir = path.with_suffix("")
    thread = _Thread(path, session_dir).read()
    main = thread.actor("main", "main", "main")
    actors = {"main": main}
    notes = thread.notes()
    api_errors = list(thread.api_errors)

    metas = {}
    for number, (sub, agent_id, meta) in enumerate(_subagents(session_dir), 1):
        key = "a%d" % number
        sub.forget_quoted(str(meta.get("toolUseId") or ""))
        actor = sub.actor(key, "subagent", str(meta.get("agentType") or "agent"))
        actor.agent_id = agent_id
        actor.description = str(meta.get("description") or "")
        actor.finished = meta.get("finished") if isinstance(meta.get("finished"), bool) else None
        actor.background = meta.get("requestShape") == "background"
        actor.prompt = sub.first_user_text
        actors[key] = actor
        metas[key] = meta
        notes.extend(sub.notes(key))
        api_errors.extend(sub.api_errors)

    dispatch = {step.tool_use_id: step for actor in actors.values() for step in actor.steps if step.tool_use_id}
    by_id = {step.id: step for actor in actors.values() for step in actor.steps}
    for key, meta in metas.items():
        actor = actors[key]
        step = dispatch.get(str(meta.get("toolUseId") or ""))
        if step is None or step.actor == key:
            notes.append("sub-agent %s (%s) has no matching call in the transcript" % (actor.name, actor.agent_id))
            continue
        actor.parent, actor.parent_step = step.actor, step.id
        step.child_actor = key
        actor.background = actor.background or step.background
        actor.description = actor.description or str(step.input.get("description") or "")
        if isinstance(step.input.get("prompt"), str) and step.input["prompt"]:
            actor.prompt = step.input["prompt"]
    for key in metas:
        turn = _turn_through_parents(actors[key], actors, by_id)
        for step in actors[key].steps:
            step.turn = turn

    api_errors.sort(key=lambda e: (e["ts"] is None, e["ts"] or 0.0))
    starts = [a.started for a in actors.values() if a.started is not None]
    ends = [a.ended for a in actors.values() if a.ended is not None]
    return Trace(
        harness="claude",
        session_id=path.stem,
        title=_title(thread),
        cwd=thread.fields.get("cwd", ""),
        git_branch=thread.fields.get("gitBranch", ""),
        version=thread.fields.get("version", ""),
        entrypoint=thread.fields.get("entrypoint", ""),
        started=min(starts) if starts else None,
        ended=max(ends) if ends else None,
        turns=thread.turns,
        actors=actors,
        compactions=thread.compactions,
        notes=notes,
        final_answer=main.final_text,
        source_path=str(path),
        api_errors=api_errors,
        harness_cost=thread.harness_cost,
        main_agent=thread.main_agent,
        truncated=thread.cut_off,
    )


# -- finding a session on disk -----------------------------------------------


class SessionNotFound(Exception):
    pass


class AmbiguousSession(Exception):
    def __init__(self, ref: str, matches: List[Path]):
        super().__init__("%r matches %d sessions" % (ref, len(matches)))
        self.matches = matches


def _projects_dir(projects_dir: Optional[Path]) -> Path:
    return Path(projects_dir) if projects_dir else Path.home() / ".claude" / "projects"


def _transcripts(projects_dir: Optional[Path]) -> List[Path]:
    root = _projects_dir(projects_dir)
    return sorted(root.glob("*/*.jsonl")) if root.is_dir() else []


def find_session(ref: str, projects_dir: Optional[Path] = None) -> Path:
    """A transcript by path, by session id, or by any part of an id that is unique."""
    try:
        as_path = Path(ref).expanduser()
        if as_path.is_file():
            return as_path
    except (OSError, RuntimeError, ValueError):
        pass  # nothing a path can be: longer than a file name may be, or under the home of a user who does not exist
    transcripts = _transcripts(projects_dir)
    for matches in ([t for t in transcripts if t.stem == ref], [t for t in transcripts if ref and ref in t.stem]):
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise AmbiguousSession(ref, matches)
    shown = ref if len(ref) <= 80 else ref[:77] + "..."
    raise SessionNotFound("no session matches %r under %s" % (shown, _projects_dir(projects_dir)))


def _first_cwd(path: Path) -> str:
    """The working directory a session started in: the first one its rows record."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"cwd"' not in line or line.startswith(_NOT_NEEDED):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and isinstance(row.get("cwd"), str) and row["cwd"]:
                    return row["cwd"]
    except OSError:
        pass
    return ""


def newest_session_for_cwd(cwd: str, projects_dir: Optional[Path] = None) -> Path:
    """The most recently written session that was started in `cwd`."""
    wanted = cwd.rstrip("/") or "/"

    def modified(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    for path in sorted(_transcripts(projects_dir), key=modified, reverse=True):
        if (_first_cwd(path).rstrip("/") or "/") == wanted:
            return path
    raise SessionNotFound("no session recorded in %s under %s" % (cwd, _projects_dir(projects_dir)))
