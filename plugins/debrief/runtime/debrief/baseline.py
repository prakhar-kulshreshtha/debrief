"""Purpose and outcome text for each step, from recorded facts only.

This is what a report says when the session's model did not narrate its own
work. Each text carries a source label so a reader can tell a recorded
description from a guess:

  recorded   the description the model wrote on the call itself
  said       the last sentence it wrote before making the call
  inferred   built here from the tool name, its arguments and its result
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .model import SCRIPT_TOOL, SHELL_TOOLS, Step, Trace, shell_commands

PURPOSE_CAP = 200
DESCRIBE_CAP = 160
COMMAND_CAP = 120
OUTCOME_CAP = 120
ERROR_CAP = 160
VALUE_CAP = 40

_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+|\n+")
_ERROR_TAGS = re.compile(r"</?tool_use_error>")
_NUMBERED_LINE = re.compile(r"^\s*(\d+)[\t→]")
_WROTE = ("The file ", "File created successfully")
_HAS_WORD = re.compile(r"[^\W_]")
_SAVED = "<persisted-output>"
_TOO_LARGE = re.compile(r"Output too large(?: \([^)]*\))?")
_FILE_TOOLS = {"Read": "file_path", "Write": "file_path", "Edit": "file_path", "NotebookEdit": "notebook_path"}


def _short(text: str, cap: int) -> str:
    return text if len(text) <= cap else text[: cap - 1] + "…"


def _lines(text: str) -> List[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _pair(key: str, value: Any) -> Optional[str]:
    """`key=value` for a plain value, None for a list or an object."""
    if isinstance(value, bool):
        return "%s=%s" % (key, "true" if value else "false")
    if isinstance(value, (int, float)):
        return "%s=%s" % (key, value)
    if isinstance(value, str):
        return "%s=%s" % (key, _short(" ".join(value.split()), VALUE_CAP))
    return None


def _pairs(given: Dict[str, Any], limit: int) -> List[str]:
    found = [p for p in (_pair(k, v) for k, v in given.items()) if p]
    return found[:limit]


def describe(step: Step) -> str:
    """One line saying what the call was, from its tool name and arguments."""
    tool, given = step.tool, step.input
    if tool in _FILE_TOOLS:
        text = ("%s %s" % (tool, _file_name(step))).strip()
    elif tool == "Glob":
        text = "Find files matching %s" % _text(given.get("pattern"))
    elif tool == "Grep":
        text = 'Search for "%s"' % _text(given.get("pattern"))
        if _text(given.get("path")):
            text += " in %s" % _text(given.get("path"))
    elif tool in SHELL_TOOLS:
        lines = _lines(_text(given.get("command")))
        text = lines[0] if lines else tool
        if len(lines) > 1:
            text = _short(text, COMMAND_CAP - 2) + " …"
        return _short(text, COMMAND_CAP)
    elif tool == SCRIPT_TOOL:
        commands, files = shell_commands(step), given.get("files")
        if commands:
            more = len(commands) - 1
            lines = _lines(commands[0])
            also = " (and %d more command%s)" % (more, "" if more == 1 else "s") if more else ""
            return _short(lines[0] if lines else tool, COMMAND_CAP - len(also)) + also
        if isinstance(files, list) and files:
            text = "Patch %s" % ", ".join(_text(f) for f in files[:3]) + (" and %d more" % (len(files) - 3) if len(files) > 3 else "")
        else:
            lines = _lines(_text(given.get("script")))
            return _short(lines[0] if lines else tool, COMMAND_CAP)
    elif tool == "apply_patch":
        files = given.get("files") if isinstance(given.get("files"), list) else []
        text = "Patch %s" % ", ".join(_text(f) for f in files[:3]) if files else "Patch"
        if len(files) > 3:
            text += " and %d more" % (len(files) - 3)
    elif tool == "spawn_agent":
        text = "Delegate to %s" % (_text(given.get("agent_type")) or "agent")
        if _text(given.get("task_name")):
            text += ": %s" % _text(given.get("task_name"))
    elif tool in ("Agent", "Task"):
        text = "Delegate to %s" % (_text(given.get("subagent_type")) or "agent")
        if _text(given.get("description")):
            text += ": %s" % _text(given.get("description"))
    elif tool == "Skill":
        text = "Load skill %s" % _text(given.get("skill"))
    elif tool == "ToolSearch":
        text = "Look up tools: %s" % _text(given.get("query"))
    elif tool == "WebFetch":
        text = "Fetch %s" % _text(given.get("url"))
    elif tool == "WebSearch":
        text = "Search the web: %s" % _text(given.get("query"))
    elif tool.startswith("mcp__") and tool.count("__") >= 2:
        _, server, name = tool.split("__", 2)
        text = " ".join(["%s via %s" % (name, server)] + _pairs(given, 2))
    else:
        first = next(iter(given.items()), None)
        pair = _pair(*first) if first else None
        text = "%s %s" % (tool, pair) if pair else tool
    return _short(text.strip(), DESCRIBE_CAP)


def _last_sentence(said: str) -> str:
    sentences = [s.strip() for s in _SENTENCE_END.split(said) if s and s.strip()]
    return _short(sentences[-1], PURPOSE_CAP) if sentences else ""


def _file_name(step: Step) -> str:
    return _text(step.input.get(_FILE_TOOLS.get(step.tool, "file_path"))).rstrip("/").rsplit("/", 1)[-1]


def _tool_outcome(step: Step) -> str:
    """A result line that reads better than the raw first line, for the tools where one is known."""
    if step.tool == "Read":
        numbers = [int(m.group(1)) for m in map(_NUMBERED_LINE.match, step.result_text.splitlines()) if m]
        if not numbers:
            return ""
        if step.result_truncated:
            return "Read from line %d (long result, shortened here)" % numbers[0]
        if len(numbers) == 1:
            return "Read 1 line (%d)" % numbers[0]
        return "Read %d lines (%d–%d)" % (len(numbers), numbers[0], numbers[-1])
    if step.tool in ("Edit", "Write", "NotebookEdit") and step.result_text.lstrip().startswith(_WROTE):
        return "%s %s" % ("Wrote" if step.tool == "Write" else "Edited", _file_name(step))
    return ""


def _outcome(step: Step, trace: Trace) -> str:
    lines = _lines(_ERROR_TAGS.sub("", step.result_text))
    if step.permission == "reject":
        return "Blocked by permission check" + (" (%s)" % step.permission_reason if step.permission_reason else "")
    if step.is_error:
        if not lines:
            return "Error (no message)"
        first = _short(lines[0], ERROR_CAP)
        return first if first.lower().startswith("error") else "Error: " + first
    if step.interrupted:
        return "Interrupted"
    if step.ended is None:
        return "No result recorded"
    if step.background:
        return "Started in the background"
    child = trace.actors.get(step.child_actor) if step.child_actor else None
    if child is not None:
        return "Returned after %d step%s" % (len(child.steps), "" if len(child.steps) == 1 else "s")
    if not lines:
        return "No output"
    if lines[0] == _SAVED:
        # The harness kept only the start of a large output; the rest is in a file this report could not find.
        size = _TOO_LARGE.match(lines[1]) if len(lines) > 1 else None
        return "%s, only a preview was kept" % (size.group(0) if size else "Large output")
    known = _tool_outcome(step)
    if known:
        return known
    # A line of nothing but punctuation ("---", "{") says less than the first line that has a word in it.
    shown = next((line for line in lines if _HAS_WORD.search(line)), lines[0])
    more = len(lines) - 1
    tail = " (+%d more line%s)" % (more, "" if more == 1 else "s") if more else ""
    return _short(shown, OUTCOME_CAP - len(tail)) + tail


def apply(trace: Trace) -> None:
    """Fill purpose and outcome on every step that has none. Text already there is kept."""
    for actor in trace.actors.values():
        for step in actor.steps:
            if not step.purpose:
                said = _last_sentence(step.said_before)
                if step.recorded_purpose:
                    step.purpose, step.purpose_source = step.recorded_purpose, "recorded"
                elif said:
                    step.purpose, step.purpose_source = said, "said"
                else:
                    step.purpose, step.purpose_source = describe(step), "inferred"
            if not step.outcome:
                step.outcome, step.outcome_source = _outcome(step, trace), "inferred"
