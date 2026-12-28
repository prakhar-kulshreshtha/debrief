"""Timings and per-scope rollups, computed from a Trace.

A scope is the main session or one sub-agent. For each one: how long it ran,
how that time splits between waiting on tools and waiting on the model, what it
used and what that is estimated to cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .cost import PriceTable, call_cost
from .model import Actor, Trace, Usage

HUMAN_TURNS = ("prompt", "command", "bash")
FAR_APART = 0.10


@dataclass
class ScopeStats:
    key: str
    label: str
    wall_s: Optional[float]
    tool_s: Optional[float]
    model_s: Optional[float]
    api_calls: int
    usage: Usage
    tool_calls: int
    errors: int
    denials: int
    models: List[str]
    cost: Optional[float]
    unpriced_models: List[str] = field(default_factory=list)
    idle_s: float = 0.0


def busy_seconds(intervals: Iterable[Tuple[float, float]]) -> float:
    """Length of the union of (start, end) pairs, so overlapping calls count once."""
    total = 0.0
    reach = None
    for start, end in sorted(intervals):
        if reach is None or start > reach:
            total += end - start
            reach = end
        elif end > reach:
            total += end - reach
            reach = end
    return total


def short_name(name: str) -> str:
    """An agent's name without its plugin prefix."""
    return name.rsplit(":", 1)[-1] if name else name


def actor_label(actor: Actor, trace: Trace) -> str:
    if actor.kind == "main":
        return "Main session (%s)" % short_name(trace.main_agent) if trace.main_agent else "Main session"
    return "%s · %s" % (actor.key, short_name(actor.name))


def _activity(actors: Iterable[Actor]) -> List[float]:
    """Every moment an actor was seen doing something."""
    seen = []
    for actor in actors:
        seen.extend(c.ts for c in actor.calls if c.ts is not None)
        for step in actor.steps:
            seen.extend(t for t in (step.started, step.ended) if t is not None)
    return sorted(seen)


def _waits(trace: Trace, actors: Iterable[Actor], kinds: Optional[Tuple[str, ...]] = None) -> List[Tuple[float, float]]:
    """Each stretch spent waiting for a turn to begin: from the last activity before it until it started.

    A turn that begins while a call is still running was not waited for.
    """
    actors = list(actors)
    activity = _activity(actors)
    running = [(s.started, s.ended) for a in actors for s in a.steps if s.started is not None and s.ended is not None]
    waits = []
    previous = None
    for turn in trace.turns:
        if turn.ts is None:
            continue
        if previous is not None and (kinds is None or turn.kind in kinds):
            before = [t for t in activity if previous <= t <= turn.ts]
            since = before[-1] if before else previous
            busy = any(start <= turn.ts <= end for start, end in running)
            if turn.ts > since and not busy:
                waits.append((since, turn.ts))
        previous = turn.ts
    return waits


def _gaps(trace: Trace, actors: Iterable[Actor], kinds: Optional[Tuple[str, ...]] = None) -> float:
    return sum(until - since for since, until in _waits(trace, actors, kinds))


def active_seconds(trace: Trace) -> Optional[float]:
    """Wall time minus the stretches where the session sat waiting for a person."""
    if trace.started is None or trace.ended is None:
        return None
    return max(0.0, trace.ended - trace.started - _gaps(trace, trace.actors.values(), HUMAN_TURNS))


def _scope(actor: Actor, trace: Trace, prices: PriceTable) -> ScopeStats:
    usage = Usage()
    cost: Optional[float] = 0.0
    unpriced: List[str] = []
    for call in actor.calls:
        usage.add(call.usage)
        dollars = call_cost(call, prices)
        if dollars is None:
            if call.model not in unpriced:
                unpriced.append(call.model)
        elif cost is not None:
            cost += dollars
    if unpriced:
        cost = None
    wall = actor.ended - actor.started if actor.started is not None and actor.ended is not None else None
    tool = busy_seconds((s.started, s.ended) for s in actor.steps if s.started is not None and s.ended is not None)
    idle = _gaps(trace, [actor]) if actor.kind == "main" else 0.0
    return ScopeStats(
        key=actor.key, label=actor_label(actor, trace), wall_s=wall, tool_s=tool,
        model_s=None if wall is None else max(0.0, wall - idle - tool),
        api_calls=len(actor.calls), usage=usage, tool_calls=len(actor.steps),
        errors=sum(1 for s in actor.steps if s.is_error),
        denials=sum(1 for s in actor.steps if s.permission == "reject"),
        models=list(actor.models), cost=cost, unpriced_models=unpriced, idle_s=idle,
    )


def scope_stats(trace: Trace, prices: PriceTable) -> List[ScopeStats]:
    """One row per actor in trace order, then a row with key "total"."""
    rows = [_scope(actor, trace, prices) for actor in trace.actors.values()]
    usage = Usage()
    models: List[str] = []
    unpriced: List[str] = []
    for row in rows:
        usage.add(row.usage)
        models.extend(m for m in row.models if m not in models)
        unpriced.extend(m for m in row.unpriced_models if m not in unpriced)
    wall = trace.ended - trace.started if trace.started is not None and trace.ended is not None else None
    rows.append(ScopeStats(
        key="total", label="Total", wall_s=wall, tool_s=None, model_s=None,
        api_calls=sum(r.api_calls for r in rows), usage=usage,
        tool_calls=sum(r.tool_calls for r in rows), errors=sum(r.errors for r in rows),
        denials=sum(r.denials for r in rows), models=models,
        cost=None if unpriced else sum(r.cost or 0.0 for r in rows), unpriced_models=unpriced,
    ))
    return rows


def recorded_cost(trace: Trace, stats: List[ScopeStats]) -> Optional[Dict[str, Any]]:
    """The harness's own total beside the estimate, when the transcript recorded one.

    The harness also counts model calls it never writes to the transcript
    (permission checks, titles, summaries), so its total is normally the larger one.
    """
    if not trace.harness_cost or not isinstance(trace.harness_cost.get("total_usd"), (int, float)):
        return None
    recorded = float(trace.harness_cost["total_usd"])
    estimated = stats[-1].cost if stats else None
    gap = None if estimated is None else recorded - estimated
    return {
        "recorded": recorded,
        "estimated": estimated,
        "gap": gap,
        "far_apart": bool(gap is not None and recorded > 0 and abs(gap) / recorded > FAR_APART),
    }


def timeline(trace: Trace) -> Dict[str, Any]:
    """Lanes of finished steps, with times in seconds from the start of the session.

    "idle" lists the stretches spent waiting for a person, so a chart can fold them away.
    """
    start = trace.started
    if start is None:
        return {"start": 0.0, "end": 0.0, "lanes": [], "turns": [], "idle": []}
    end = trace.ended if trace.ended is not None else start

    def at(t: float) -> float:
        return round(t - start, 3)

    lanes = []
    for actor in trace.actors.values():
        bars = [{"id": s.id, "t0": at(s.started), "t1": at(s.ended), "tool": s.tool, "error": s.is_error}
                for s in actor.steps if s.started is not None and s.ended is not None]
        span = [at(actor.started), at(actor.ended)] if actor.started is not None and actor.ended is not None else None
        lanes.append({"key": actor.key, "label": actor_label(actor, trace), "span": span, "bars": bars})
    turns = [{"t": at(t.ts), "kind": t.kind, "index": t.index} for t in trace.turns if t.ts is not None]
    idle = [[at(since), at(until)] for since, until in _waits(trace, trace.actors.values(), HUMAN_TURNS)]
    return {"start": 0.0, "end": at(end), "lanes": lanes, "turns": turns, "idle": idle}
