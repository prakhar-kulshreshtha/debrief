"""Whether a session asked for a report.

The skill's text carries one line, the mark. A harness records the text of a skill it
loads in the session's transcript, so a session that ran the skill can be told from one
that did not, and the skill never has to write a file.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Union

SENTINEL = "debrief-mark: report this session when it ends"
# The skill has the model end on this line, so a person watching knows a report is coming.
CLOSING = "Debrief: a report of this session will be written to results/ when it ends."
_CLOSING_START = "Debrief: a report of this session will be written"


def answer(last: str, before: str = "") -> str:
    """The session's answer, given the last thing the model wrote and the thing before that.

    The closing line is about the report, not the task. It is left off, and when it is
    all the last message holds, the answer is the message before it.
    """
    lines = last.rstrip().split("\n")
    if not lines[-1].strip().startswith(_CLOSING_START):
        return last
    return "\n".join(lines[:-1]).rstrip() or before or last


def _text(row: dict) -> str:
    content: Any = (row.get("message") or {}).get("content") if isinstance(row.get("message"), dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(block.get("text") or "") for block in content if isinstance(block, dict))
    return ""


def _codex_marked(rows: list) -> bool:
    """Codex puts a skill the user called in a user message that opens with <skill>. A skill
    the model picks up by itself is a file it reads, so there the mark is in a tool's output."""
    for row in rows:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        kind = payload.get("type")
        if kind == "message" and payload.get("role") == "user":
            text = _text({"message": payload})
            if text.lstrip().startswith("<skill>") and SENTINEL in text:
                return True
        elif kind in ("function_call_output", "custom_tool_call_output"):
            output = payload.get("output")
            if SENTINEL in (output if isinstance(output, str) else _text({"message": {"content": output}})):
                return True
    return False


def is_marked(path: Union[str, Path]) -> bool:
    """True when the transcript shows the skill being loaded.

    Claude Code writes a loaded skill as a user row flagged isMeta, whether the model
    called it or the user typed its command. Nothing a user types and nothing a tool
    returns is flagged that way, so quoting the mark does not set it.
    """
    from .adapters import codex  # here, not at the top: the adapters use this module too

    try:
        if codex.is_rollout(Path(path)):
            return _codex_marked(codex.read_rows(Path(path))[0])
        with open(str(path), "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if SENTINEL not in line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(row, dict) and row.get("type") == "user" and row.get("isMeta") and SENTINEL in _text(row):
                    return True
    except OSError:
        pass
    return False
