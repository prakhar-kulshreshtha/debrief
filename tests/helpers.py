"""Synthetic Claude Code sessions in the real on-disk shape.

Tests never read real transcripts, because those hold account ids. This builder
writes rows shaped like the ones Claude Code 2.1 writes, so the adapter is tested
against the format it will meet.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone.utc)
SESSION_ID = "11111111-2222-3333-4444-555555555555"
_UNSET = object()


def T(sec=0.0):
    """Timestamp `sec` seconds after 2026-12-24T10:00:00Z, written as transcripts write it."""
    t = BASE + timedelta(seconds=sec)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (t.microsecond // 1000)


def usage(input=0, output=0, w5=0, w1h=0, read=0, web_search=0,
          speed="standard", service_tier="standard", inference_geo="global"):
    return {
        "input_tokens": input,
        "cache_creation_input_tokens": w5 + w1h,
        "cache_read_input_tokens": read,
        "output_tokens": output,
        "output_tokens_details": {"thinking_tokens": 0},
        "server_tool_use": {"web_search_requests": web_search, "web_fetch_requests": 0},
        "service_tier": service_tier,
        "cache_creation": {"ephemeral_1h_input_tokens": w1h, "ephemeral_5m_input_tokens": w5},
        "inference_geo": inference_geo,
        "speed": speed,
    }


_usage = usage  # TranscriptBuilder.assistant has a parameter named usage


def text(s):
    return {"type": "text", "text": s}


def thinking(s):
    return {"type": "thinking", "thinking": s, "signature": "sig"}


def tool_use(id, name, input):
    return {"type": "tool_use", "id": id, "name": name, "input": input}


class TranscriptBuilder:
    """Writes `<root>/<session_id>.jsonl`. `root` plays the part of one project folder."""

    def __init__(self, root, session_id=SESSION_ID, cwd="/work/proj",
                 entrypoint="cli", git_branch="main", version="2.1.358", _sidechain=None):
        self.root = Path(root)
        self.session_id = session_id
        self.cwd = cwd
        self.entrypoint = entrypoint
        self.git_branch = git_branch
        self.version = version
        self._sidechain = _sidechain
        self._n = 0
        if _sidechain is None:
            self.path = self.root / (session_id + ".jsonl")
        else:
            self.path = self.root / session_id / "subagents" / ("agent-%s.jsonl" % _sidechain)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    # -- low level -----------------------------------------------------------

    def raw_line(self, line):
        """Append one line exactly as given, valid JSON or not."""
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def raw(self, row):
        self.raw_line(json.dumps(row))

    def _row(self, type_, ts, **fields):
        """A conversation row with the envelope every such row carries."""
        self._n += 1
        row = {"parentUuid": None, "isSidechain": self._sidechain is not None, "type": type_}
        row.update(fields)
        row.update({
            "uuid": "uuid-%s-%04d" % (self._sidechain or "main", self._n),
            "timestamp": ts,
            "userType": "external",
            "entrypoint": self.entrypoint,
            "cwd": self.cwd,
            "sessionId": self.session_id,
            "version": self.version,
            "gitBranch": self.git_branch,
        })
        if self._sidechain is not None:
            row["agentId"] = self._sidechain
        self.raw(row)
        return row

    # -- rows ----------------------------------------------------------------

    def prompt(self, text, ts, origin="human", **row_extra):
        """A user prompt. origin=None writes the old form with no origin field."""
        fields = {"message": {"role": "user", "content": text}}
        if origin == "human":
            fields.update(origin={"kind": "human"}, promptSource="typed", turnOrigin="human")
        elif origin == "task-notification":
            fields.update(origin={"kind": "task-notification", "producer": "session-task", "runId": "run-1"},
                          promptSource="system", turnOrigin="task_notification")
        elif origin == "peer":
            fields.update(origin={"kind": "peer", "from": "peer-1", "senderTaskId": "peer-1"},
                          isMeta=True)
        elif origin is not None:
            fields.update(origin=origin)
        fields.update(row_extra)
        return self._row("user", ts, **fields)

    def assistant(self, msg_id, blocks, ts, usage=_UNSET, model="claude-opus-5-6",
                  stop_reason=None, **row_extra):
        """One assistant message, written as ONE ROW PER BLOCK.

        Every row repeats the same message id and the same usage, as on disk.
        usage=None writes rows with no usage at all.
        """
        if usage is _UNSET:
            usage = _usage()
        if stop_reason is None:
            stop_reason = "tool_use" if any(b.get("type") == "tool_use" for b in blocks) else "end_turn"
        for i, block in enumerate(blocks):
            message = {"model": model, "id": msg_id, "type": "message", "role": "assistant",
                       "content": [block], "stop_reason": stop_reason, "stop_sequence": None}
            if usage is not None:
                message["usage"] = usage
            self._row("assistant", ts, message=message, apiBlockIndex=i,
                      requestId="req_" + msg_id, **row_extra)

    def call_started(self, tool_use_id, name, ts, input=None):
        self.raw({"type": "call-started", "sessionId": self.session_id, "timestamp": ts,
                  "toolUseId": tool_use_id, "name": name, "input": input or {}})

    def result(self, tool_use_id, content, ts, is_error=False, decision="accept", reason="",
               tool_use_result=None, **row_extra):
        """The user row that carries a tool result. decision=None leaves permissionDecision out."""
        block = {"tool_use_id": tool_use_id, "type": "tool_result", "content": content}
        if is_error:
            block["is_error"] = True
        fields = {"message": {"role": "user", "content": [block]}}
        if tool_use_result is not None:
            fields["toolUseResult"] = tool_use_result
        if decision is not None:
            permission = {"decision": decision, "source": "config"}
            if reason:
                permission["reasonType"] = reason
            fields["permissionDecision"] = permission
        fields.update(row_extra)
        return self._row("user", ts, **fields)

    def system(self, subtype, ts, **fields):
        return self._row("system", ts, subtype=subtype, **fields)

    # -- sub-agents ----------------------------------------------------------

    def subagent(self, agent_id, agent_type, tool_use_id, description="", finished=True,
                 model="claude-opus-5-6", **meta_extra):
        """Write `agent-<id>.meta.json` and return a builder for `agent-<id>.jsonl`."""
        sub = TranscriptBuilder(self.root, session_id=self.session_id, cwd=self.cwd,
                                entrypoint=self.entrypoint, git_branch=self.git_branch,
                                version=self.version, _sidechain=agent_id)
        meta = {"agentType": agent_type, "description": description, "toolUseId": tool_use_id,
                "spawnDepth": 1, "model": model, "finished": finished}
        meta.update(meta_extra)
        (sub.path.parent / ("agent-%s.meta.json" % agent_id)).write_text(
            json.dumps(meta), encoding="utf-8")
        return sub


# -- Codex ---------------------------------------------------------------------------------

CODEX_ID = "019f0000-aaaa-7bbb-8ccc-0000000c0de5"


class RolloutBuilder:
    """Writes `<root>/2026/12/24/rollout-2026-12-24T10-00-00-<id>.jsonl`, shaped like Codex CLI 0.149 writes it.

    `root` plays the part of `~/.codex/sessions`. Token counts are given per request and
    written the way Codex writes them: the request's own usage beside a running total.
    """

    def __init__(self, root, session_id=CODEX_ID, cwd="/work/proj", source="exec", model="gpt-5.6-sol", spawned_by=None):
        self.root, self.session_id, self.model = Path(root), session_id, model
        self.path = self.root / "2026" / "12" / "24" / ("rollout-2026-12-24T10-00-00-%s.jsonl" % session_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self._n = 0
        self._total = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0,
                       "output_tokens": 0, "reasoning_output_tokens": 0, "total_tokens": 0}
        meta = {"id": session_id, "session_id": session_id, "timestamp": T(0), "cwd": cwd, "originator": "codex_exec",
                "cli_version": "0.149.1", "model_provider": "openai", "history_mode": "paginated",
                "source": source, "thread_source": "user", "git": {"branch": "main", "commit_hash": "abc", "repository_url": ""}}
        if spawned_by:
            meta.update(source={"subagent": {"thread_spawn": dict(spawned_by)}}, thread_source="subagent",
                        parent_thread_id=spawned_by.get("parent_thread_id"), agent_nickname=spawned_by.get("agent_nickname"))
        self.row("session_meta", T(0), meta)
        self.row("turn_context", T(0), {"turn_id": "turn-1", "cwd": cwd, "model": model, "approval_policy": "never"})

    def raw_line(self, line):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def row(self, type_, ts, payload):
        self._n += 1
        self.raw_line(json.dumps({"timestamp": ts, "type": type_, "payload": payload, "ordinal": self._n}))

    def event(self, kind, ts, **fields):
        self.row("event_msg", ts, dict({"type": kind}, **fields))

    def item(self, kind, ts, **fields):
        self.row("response_item", ts, dict({"type": kind}, **fields))

    def started(self, ts, turn="turn-1"):
        self.event("task_started", ts, turn_id=turn, model_context_window=272000)

    def complete(self, ts, last=None, turn="turn-1"):
        self.event("task_complete", ts, turn_id=turn, last_agent_message=last, duration_ms=1000)

    def aborted(self, ts, turn="turn-1"):
        self.event("turn_aborted", ts, turn_id=turn, reason="interrupted")

    def user(self, text_, ts):
        self.item("message", ts, role="user", content=[{"type": "input_text", "text": text_}])

    def say(self, text_, ts, phase="commentary"):
        self.item("message", ts, role="assistant", phase=phase, content=[{"type": "output_text", "text": text_}])

    def call(self, call_id, name, args, ts, namespace=None):
        fields = {"name": name, "arguments": json.dumps(args), "call_id": call_id}
        if namespace:
            fields["namespace"] = namespace
        self.item("function_call", ts, **fields)

    def output(self, call_id, out, ts):
        self.item("function_call_output", ts, call_id=call_id, output=out)

    def script(self, call_id, source, ts, name="exec"):
        self.item("custom_tool_call", ts, id="ctc_" + call_id, status="completed", call_id=call_id, name=name, input=source)

    def script_output(self, call_id, out, ts):
        self.item("custom_tool_call_output", ts, call_id=call_id, output=[{"type": "input_text", "text": out}])

    def tokens(self, ts, input=0, cached=0, output=0, reasoning=0, repeat=False):
        """One request's usage. `input` counts everything sent, cached part included, as Codex counts it."""
        last = {"input_tokens": input, "cached_input_tokens": cached, "cache_write_input_tokens": 0,
                "output_tokens": output, "reasoning_output_tokens": reasoning, "total_tokens": input + output}
        if not repeat:
            for key in self._total:
                self._total[key] += last[key]
            self._last = last
        self.event("token_count", ts, info={"total_token_usage": dict(self._total), "last_token_usage": dict(self._last),
                                             "model_context_window": 272000}, rate_limits=None)

    def spawned(self, call_id, thread_id, agent_path, ts, kind="started"):
        self.event("item_completed", ts, thread_id=self.session_id, turn_id="turn-1", completed_at_ms=0,
                   item={"type": "SubAgentActivity", "id": call_id, "kind": kind, "agent_thread_id": thread_id,
                         "agent_path": agent_path, "model": self.model, "reasoning_effort": "medium"})
