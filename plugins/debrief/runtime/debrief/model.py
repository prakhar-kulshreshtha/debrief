"""The normalized trace of one agent session.

Each adapter reads its harness's own transcript format into these dataclasses.
Everything after the adapter (timings, cost, flags, redaction, rendering) reads
only these, so nothing downstream knows which harness produced the session.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_TS = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$"
)


def parse_ts(s: Optional[str]) -> Optional[float]:
    """ISO-8601 timestamp to epoch seconds. None for missing or unparseable input.

    Handles a trailing Z, any number of fractional digits and numeric offsets.
    A timestamp with no zone is read as UTC.
    """
    if not isinstance(s, str):
        return None
    m = _TS.match(s.strip())
    if not m:
        return None
    year, month, day, hour, minute, second = (int(g) for g in m.groups()[:6])
    if not 2000 <= year < 2200:
        return None  # not when a session ran; such a value would also overflow once turned into a local time
    try:
        whole = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        return None
    seconds = whole.timestamp() + (float(m.group(7)) if m.group(7) else 0.0)
    zone = m.group(8)
    if zone and zone != "Z":
        digits = zone[1:].replace(":", "")
        offset = int(digits[:2]) * 3600 + int(digits[2:]) * 60
        seconds -= offset if zone[0] == "+" else -offset
    return seconds


def _known(cls: type, d: Dict[str, Any]) -> Dict[str, Any]:
    """The entries of d that are fields of cls, so newer files load in older code."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in d.items() if k in names}


# Tools that run one shell command, given as input["command"]: Claude Code's and Codex's.
SHELL_TOOLS = ("Bash", "exec_command", "shell")
# Codex's code mode: a script that runs shell commands. The adapter lists them in input["commands"].
SCRIPT_TOOL = "exec"


def shell_commands(step: "Step") -> List[str]:
    """The shell commands a call runs, for the tools that run any."""
    if step.tool in SHELL_TOOLS:
        command = step.input.get("command")
        return [command] if isinstance(command, str) and command else []
    if step.tool == SCRIPT_TOOL:
        commands = step.input.get("commands")
        return [c for c in commands if isinstance(c, str) and c] if isinstance(commands, list) else []
    return []


@dataclass
class Usage:
    input: int = 0
    output: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_read: int = 0
    web_search: int = 0

    def add(self, other: "Usage") -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    @property
    def tokens(self) -> int:
        """Tokens processed fresh. Cache reads are left out, as the old reports did."""
        return self.input + self.output + self.cache_write_5m + self.cache_write_1h

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Usage":
        return cls(**_known(cls, d))


@dataclass
class ApiCall:
    """One model request. Its usage is counted once, however many rows record it."""

    id: str
    model: str
    ts: Optional[float]
    usage: Usage
    speed: str = "standard"
    service_tier: str = "standard"
    inference_geo: str = ""
    stop_reason: str = ""
    overhead: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ApiCall":
        kw = _known(cls, d)
        kw["usage"] = Usage.from_dict(kw.get("usage") or {})
        return cls(**kw)


@dataclass
class Step:
    """One tool call and what came back."""

    id: str
    tool_use_id: str
    actor: str
    tool: str
    input: Dict[str, Any]
    said_before: str = ""
    recorded_purpose: str = ""
    started: Optional[float] = None
    ended: Optional[float] = None
    result_text: str = ""
    result_bytes: int = 0
    result_truncated: bool = False
    is_error: bool = False
    permission: str = ""
    permission_reason: str = ""
    interrupted: bool = False
    background: bool = False
    child_actor: Optional[str] = None
    turn: int = 0
    purpose: str = ""
    purpose_source: str = ""
    outcome: str = ""
    outcome_source: str = ""

    @property
    def duration(self) -> Optional[float]:
        if self.started is None or self.ended is None:
            return None
        return self.ended - self.started

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Step":
        return cls(**_known(cls, d))


@dataclass
class Actor:
    """The main thread or one sub-agent. kind is "main" or "subagent"."""

    key: str
    kind: str
    name: str
    description: str = ""
    prompt: str = ""
    parent: Optional[str] = None
    parent_step: Optional[str] = None
    agent_id: str = ""
    models: List[str] = field(default_factory=list)
    started: Optional[float] = None
    ended: Optional[float] = None
    finished: Optional[bool] = None
    background: bool = False
    steps: List[Step] = field(default_factory=list)
    calls: List[ApiCall] = field(default_factory=list)
    final_text: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Actor":
        kw = _known(cls, d)
        kw["steps"] = [Step.from_dict(s) for s in kw.get("steps") or []]
        kw["calls"] = [ApiCall.from_dict(c) for c in kw.get("calls") or []]
        return cls(**kw)


@dataclass
class Turn:
    """One prompt. kind is prompt, command, bash, notification or peer."""

    index: int
    prompt: str
    kind: str
    ts: Optional[float]
    duration_ms: Optional[int] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Turn":
        return cls(**_known(cls, d))


@dataclass
class Trace:
    harness: str
    session_id: str
    title: str = ""
    cwd: str = ""
    git_branch: str = ""
    version: str = ""
    entrypoint: str = ""
    started: Optional[float] = None
    ended: Optional[float] = None
    turns: List[Turn] = field(default_factory=list)
    actors: Dict[str, Actor] = field(default_factory=dict)
    compactions: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    final_answer: str = ""
    source_path: str = ""
    narration: Optional[Dict[str, Any]] = None
    launcher: Optional[Dict[str, Any]] = None
    # Model requests that failed outright: {"ts", "actor", "error", "text"}.
    api_errors: List[Dict[str, Any]] = field(default_factory=list)
    # The harness's own running total for the session, when it recorded one.
    harness_cost: Optional[Dict[str, Any]] = None
    # Set when the whole session ran as a named agent (claude --agent NAME).
    main_agent: str = ""
    # The main transcript's last line is not a whole row: the process died while writing it.
    truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Trace":
        kw = _known(cls, d)
        kw["turns"] = [Turn.from_dict(t) for t in kw.get("turns") or []]
        kw["actors"] = {k: Actor.from_dict(a) for k, a in (kw.get("actors") or {}).items()}
        return cls(**kw)
