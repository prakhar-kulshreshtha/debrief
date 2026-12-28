"""One self-contained HTML page for one session.

Everything a reader needs is written into the page here, so it works with
JavaScript off; the script at the end only adds tooltips and keyboard movement
on the timeline. The page asks the network for nothing.

Text that came out of a transcript is never trusted. Markup is built only with
`h()`, which escapes every value that is not already `Html`, so a string cannot
reach the page unescaped by being forgotten.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import __version__
from .analyze import HUMAN_TURNS, ScopeStats, active_seconds, recorded_cost, short_name
from .baseline import describe
from .cost import PriceTable
from .flags import Signals, Verdict, final_failure, repeat_key
from .markup import EMPTY, Html, h
from .markup import join as _all
from .mdlite import opening, outline
from .mdlite import render as markdown
from .model import Actor, Step, Trace, Turn, shell_commands

ANSWER_WHOLE = 600       # a final answer up to this many characters is shown as it is
ANSWER_OPENING = 360     # a longer one shows about this much, with all of it behind a button
SECTIONS_NAMED = 6       # headings of the rest that are named beside the opening
PROMPT_CAP = 600         # the same for a prompt, a sub-agent's task and what it returned
FIELD_CAP = 16000        # characters of one input field shown; longer ones keep their head and tail
FIELD_HEAD = 12000
FIELD_TAIL = 4000
LINKS_PER_CHIP = 5

FOLD_WIDTH = 2.4         # percent of the timeline a folded idle stretch takes
MIN_FOLD_S = 60.0        # a shorter wait is always drawn to scale
MAX_FOLDS = 12
MAX_ROWS = 4             # rows a lane may grow to when calls overlap
MARK_BASE = 1.4          # percent of the timeline a prompt mark takes: this much, plus
MARK_CHAR = 0.9          # this much for each character in it, plus
MARK_MANY = 0.6          # this much for the heavier outline of a shared mark. Measured on a tape about
                         # 840 px wide (a laptop screen); one-character marks fit either side of a fold.
TICK_ROOM = 6.0          # percent of the timeline an axis label needs to itself
GAP_ROOM = 9.0
TICK_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 43200, 86400)

HARNESS = {"claude": "Claude Code", "codex": "Codex"}
LEVELS = {"PASS": ("Pass", "ok"), "WARN": ("Warn", "flag"), "FAIL": ("Fail", "x")}
TURN_KINDS = {
    "prompt": "Prompt", "command": "Command", "bash": "Shell command",
    "notification": "Task notification", "peer": "Message from another session",
}
SOURCES = {
    "recorded": ("recorded", "Written by the model on the call itself"),
    "said": ("said", "The last thing the model wrote before making the call"),
    "inferred": ("inferred", "Worked out here from the call and its result"),
    "narration": ("narrated", "Told by the session's own model afterwards"),
}


# -- numbers and times as a reader wants them --------------------------------

def duration_text(seconds: Optional[float]) -> str:
    if seconds is None:
        return "–"
    seconds = max(0.0, float(seconds))
    if seconds < 9.95:
        return "%.1fs" % seconds
    whole = int(round(seconds))
    if whole < 60:
        return "%ds" % whole
    if whole < 3600:
        return "%dm %02ds" % divmod(whole, 60)
    return "%dh %02dm" % (whole // 3600, whole % 3600 // 60)


def offset_text(seconds: Optional[float]) -> str:
    """Time since the session began, as +m:ss or +h:mm:ss."""
    if seconds is None:
        return ""
    whole = int(max(0.0, seconds))
    hours, rest = divmod(whole, 3600)
    if hours:
        return "+%d:%02d:%02d" % (hours, rest // 60, rest % 60)
    return "+%d:%02d" % (rest // 60, rest % 60)


def size_text(count: int) -> str:
    size = float(max(0, count))
    if size < 1024:
        return "%d B" % size
    for unit in ("KB", "MB"):
        size /= 1024
        if size < 1024:
            return "%.1f %s" % (size, unit)
    return "%.1f GB" % (size / 1024)


def money_text(dollars: Optional[float]) -> str:
    """Dollars with enough digits to tell two cheap runs apart. None is "n/a", never a guess.

    A dollar or more gets cents. Less than a dollar gets three significant digits,
    without trailing zeros past the cents: $0.975, $0.013, $0.0042.
    """
    if dollars is None:
        return "n/a"
    if dollars < 0:
        return "-" + money_text(-dollars)
    if dollars >= 1 or dollars == 0:
        return "$%.2f" % dollars
    digits = max(2, 2 - int(math.floor(math.log10(dollars))))
    whole, _, cents = ("%.*f" % (digits, dollars)).partition(".")
    return "$%s.%s" % (whole, cents.rstrip("0").ljust(2, "0"))


def _count(number: Any) -> str:
    return "{:,}".format(number) if isinstance(number, int) and not isinstance(number, bool) else str(number)


def _n(count: int, one: str, many: str = "") -> str:
    return "%s %s" % (_count(count), one if count == 1 else (many or one + "s"))


def _pct(value: float) -> str:
    return ("%.3f" % value).rstrip("0").rstrip(".")


def _number(value: Any) -> Optional[float]:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _stamp(ts: Optional[float], date: bool = True) -> Html:
    """A moment in the reader's local time, with the exact UTC time kept in the markup."""
    if ts is None:
        return Html("–")
    utc = datetime.fromtimestamp(ts, timezone.utc)
    local = utc.astimezone()
    shown = local.strftime("%d %b %Y, %H:%M:%S" if date else "%H:%M:%S")
    return h('<time datetime="%s">%s</time>', utc.strftime("%Y-%m-%dT%H:%M:%SZ"), shown)


def _zone(ts: Optional[float]) -> str:
    if ts is None:
        return ""
    offset = datetime.fromtimestamp(ts, timezone.utc).astimezone().strftime("%z")
    return "UTC%s:%s" % (offset[:3], offset[3:5]) if len(offset) >= 5 else ""


def _clip(text: str) -> str:
    """A long field keeps its start and its end; the note says how much is missing."""
    if len(text) <= FIELD_CAP:
        return text
    left_out = len(text) - FIELD_HEAD - FIELD_TAIL
    return "%s\n… [%s characters left out here; the trace file has them all] …\n%s" % (
        text[:FIELD_HEAD], _count(left_out), text[-FIELD_TAIL:])


def _icon(name: str) -> Html:
    return h('<svg class="ico" aria-hidden="true" focusable="false"><use href="#i-%s"/></svg>', name)


def _collapsed(text: str, cap: int, classes: str = "") -> Html:
    """Text shown whole when short. Otherwise its start, with all of it behind a control.

    The control is a <details>, so it opens without JavaScript. It comes first in
    the markup so that a plain sibling rule can hide the preview once it is open.
    """
    text = text.strip("\n")
    classes = "prose " + classes if classes else "prose"
    if len(text) <= cap:
        return h('<div class="%s">%s</div>', classes, text)
    start = text[:cap]
    space = max(start.rfind(" "), start.rfind("\n"))
    if space > cap - 80:
        start = start[:space]
    return h('<div class="clip"><details><summary><span class="closed">Show all %s characters</span>'
             '<span class="opened">Show the start only</span></summary><div class="%s">%s</div></details>'
             '<div class="%s preview">%s…</div></div>', _count(len(text)), classes, text, classes, start.rstrip())


def _anchors(prefix: str, names: Iterable[str]) -> Dict[str, str]:
    """An id for each name that is safe in a link, and unique even when two names clean up alike."""
    used: Dict[str, int] = {}
    out: Dict[str, str] = {}
    for name in names:
        base = prefix + (re.sub(r"[^A-Za-z0-9._-]", "-", str(name)) or "x")
        used[base] = used.get(base, 0) + 1
        out[name] = base if used[base] == 1 else "%s-%d" % (base, used[base])
    return out


def _script_json(value: Any) -> Html:
    """JSON that cannot end the script element it sits in, whatever text it carries."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    for raw, written in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
                         ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(raw, written)
    return Html(text)


# -- the timeline's horizontal scale -----------------------------------------

def _folds(idle: Sequence[Sequence[float]], end: float) -> List[Tuple[float, float]]:
    """The idle stretches worth folding: each would otherwise take over twice a fold's width."""
    chosen: List[Tuple[float, float]] = []
    for start, stop in sorted(((float(a), float(b)) for a, b in idle), key=lambda g: g[0] - g[1]):
        if len(chosen) == MAX_FOLDS:
            break
        drawn = end - sum(b - a for a, b in chosen)
        room = 100.0 - FOLD_WIDTH * len(chosen)
        share = (stop - start) / drawn * room if drawn > 0 else 0.0
        if stop - start < MIN_FOLD_S or share <= 2 * FOLD_WIDTH:
            break  # every stretch after this one is shorter still
        chosen.append((start, stop))
    return sorted(chosen)


class _Scale:
    """Seconds since the session began to a position in percent, with the folds at a fixed width."""

    def __init__(self, end: float, idle: Sequence[Sequence[float]]):
        self.end = max(0.0, end)
        folds = _folds(idle, self.end)
        self.drawn = self.end - sum(b - a for a, b in folds)
        room = 100.0 - FOLD_WIDTH * len(folds)
        self.pieces: List[Tuple[float, float, float, float, bool]] = []
        at = x = 0.0
        for start, stop in folds:
            width = (start - at) / self.drawn * room if self.drawn > 0 else 0.0
            self.pieces.append((at, start, x, x + width, False))
            self.pieces.append((start, stop, x + width, x + width + FOLD_WIDTH, True))
            at, x = stop, x + width + FOLD_WIDTH
        self.pieces.append((at, self.end, x, 100.0, False))

    def x(self, t: float) -> float:
        t = min(max(t, 0.0), self.end)
        for t0, t1, x0, x1, _ in self.pieces:
            if t <= t1:
                return x0 if t1 <= t0 else x0 + (t - t0) / (t1 - t0) * (x1 - x0)
        return 100.0

    def labels(self) -> List[Tuple[float, str, str]]:
        """Axis labels as (position, text, kind), left to right, dropping any that would collide."""
        kept: List[Tuple[float, str, str]] = []
        for t0, t1, x0, x1, folded in self.pieces:
            x = (x0 + x1) / 2
            if folded and all(abs(x - k[0]) >= GAP_ROOM for k in kept):
                kept.append((x, "%s idle" % duration_text(t1 - t0), "gap"))
        step = next((s for s in TICK_STEPS if self.drawn / s <= 8), 0) or 86400 * math.ceil(self.drawn / 8 / 86400)
        for t0, t1, _, _, folded in self.pieces:
            t = math.ceil(t0 / step - 1e-9) * step
            while not folded and t <= t1 + 1e-9:
                x = self.x(t)
                if all(abs(x - k[0]) >= (GAP_ROOM if k[2] == "gap" else TICK_ROOM) for k in kept):
                    kept.append((x, offset_text(t)[1:], "tick"))
                t += step
        return sorted(kept)


def _mark(spots: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One prompt mark for the turns it stands for: what it shows, where it sits and the room it takes."""
    first, last = spots[0], spots[-1]
    if len(spots) == 1:
        sign = first["sign"]
    else:
        numbers = [spot["number"] for spot in spots if spot["number"]]
        sign = "%d–%d" % (numbers[0], numbers[-1]) if len(numbers) > 1 else \
            (str(numbers[0]) if numbers else first["sign"]) + "+"
    half = (MARK_BASE + MARK_CHAR * len(sign) + (MARK_MANY if len(spots) > 1 else 0)) / 2
    return {"spots": spots, "sign": sign, "half": half, "x": min(max((first["x"] + last["x"]) / 2, half), 100 - half)}


def _rows(bars: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """A row for every bar, so calls that ran at the same time sit one above the other."""
    ends: List[float] = []
    rows: Dict[str, int] = {}
    for bar in sorted(bars, key=lambda b: (b["t0"], b["t1"])):
        row = next((i for i, end in enumerate(ends) if bar["t0"] >= end), None)
        if row is None and len(ends) < MAX_ROWS:
            ends.append(bar["t1"])
            row = len(ends) - 1
        elif row is None:
            row = min(range(len(ends)), key=lambda i: ends[i])
            ends[row] = max(ends[row], bar["t1"])
        else:
            ends[row] = bar["t1"]
        rows[bar["id"]] = row
    return rows


# -- the page ------------------------------------------------------------------

class _Report:
    def __init__(self, trace: Trace, stats: List[ScopeStats], tl: Dict[str, Any], signals: Signals,
                 verdict: Verdict, prices: PriceTable, redactions: Optional[int]):
        self.trace, self.stats, self.tl = trace, stats, tl
        self.signals, self.verdict, self.prices, self.redactions = signals, verdict, prices, redactions
        self.rows = {row.key: row for row in stats}
        self.total = self.rows.get("total")
        self.main = next((a for a in trace.actors.values() if a.kind == "main"), None)
        self.subs = [a for a in trace.actors.values() if a.kind != "main"]
        self.steps = [s for a in trace.actors.values() for s in a.steps]
        self.by_id = {s.id: s for s in self.steps}
        self.owner = {s.id: a for a in trace.actors.values() for s in a.steps}
        self.step_anchor = _anchors("s-", [s.id for s in self.steps])
        self.agent_anchor = _anchors("a-", [a.key for a in self.subs])
        self.harness = HARNESS.get(trace.harness, trace.harness or "the harness")
        self.prompt_no: Dict[int, int] = {}
        for turn in trace.turns:
            if turn.kind == "prompt":
                self.prompt_no[turn.index] = len(self.prompt_no) + 1
        self.events = self._events()

    # -- shared ----------------------------------------------------------------

    def at(self, ts: Optional[float]) -> str:
        if ts is None or self.trace.started is None:
            return ""
        return offset_text(ts - self.trace.started)

    def who(self, actor: Optional[Actor]) -> str:
        if actor is None or actor.kind == "main":
            return "Main session"
        return "%s %s" % (actor.key, short_name(actor.name))

    def who_html(self, actor: Optional[Actor]) -> Html:
        if actor is None or actor.kind == "main":
            return Html("Main session")
        return h('<span class="key">%s</span> %s', actor.key, short_name(actor.name))

    def _events(self) -> List[Dict[str, Any]]:
        """Things that happened between calls: failed model requests and compactions, in time order."""
        subs = {a.key for a in self.subs}
        found = []
        for error in self.trace.api_errors:
            found.append({"kind": "api", "ts": _number(error.get("ts")),
                          "actor": error.get("actor") if error.get("actor") in subs else "main",
                          "text": str(error.get("text") or ""), "code": str(error.get("error") or "")})
        for compaction in self.trace.compactions:
            found.append({"kind": "compact", "ts": _number(compaction.get("ts")), "actor": "main",
                          "trigger": str(compaction.get("trigger") or ""),
                          "before": compaction.get("pre_tokens"), "after": compaction.get("post_tokens")})
        found.sort(key=lambda e: (e["ts"] is None, e["ts"] or 0.0))
        for number, event in enumerate(found, 1):
            event["id"] = "e-%d" % number
        return found

    # -- 1. masthead -------------------------------------------------------------

    def _masthead(self) -> Html:
        t = self.trace
        mode = "" if not t.entrypoint else "headless" if t.entrypoint.startswith("sdk") or t.entrypoint == "exec" else "interactive"
        kicker = "Debrief of %s session" % " ".join(
            word for word in ("an" if mode == "interactive" else "a", mode, self.harness) if word)
        word, icon = LEVELS.get(self.verdict.level, (self.verdict.level, "flag"))
        level = self.verdict.level.lower() if self.verdict.level in LEVELS else "warn"
        wall = t.ended - t.started if t.started is not None and t.ended is not None else None
        models = list(self.total.models) if self.total else []
        for actor in t.actors.values():
            models.extend(m for m in actor.models if m not in models)
        same_day = t.started is not None and t.ended is not None and \
            datetime.fromtimestamp(t.started).date() == datetime.fromtimestamp(t.ended).date()
        facts: List[Tuple[str, Any]] = [
            ("Session", t.session_id[-5:] or "unknown"),
            ("Started", _all([_stamp(t.started), _zone(t.started)], " ")),
            ("Ended", _stamp(t.ended, date=not same_day)),
            ("Wall time", duration_text(wall)),
            ("Models" if len(models) > 1 else "Model", ", ".join(models) or "none recorded"),
        ]
        if t.main_agent:
            facts.append(("Run as agent", short_name(t.main_agent)))
        return h(
            '<header class="band"><div class="wrap"><p class="kicker">%s</p><h1>%s</h1>'
            '<p class="verdict %s">%s<strong>%s</strong> <span class="why">%s</span></p>'
            '<dl class="facts">%s</dl></div></header>',
            kicker, t.title.strip() or "Untitled session", level, _icon(icon), word, self.verdict.reason,
            _all(h("<div><dt>%s</dt><dd>%s</dd></div>", label, value) for label, value in facts))

    # -- 2. at a glance ------------------------------------------------------------

    def _tiles(self) -> Html:
        t = self.trace
        wall = t.ended - t.started if t.started is not None and t.ended is not None else None
        active = active_seconds(t)
        waited = wall is not None and active is not None and wall - active >= 1
        usage = self.total.usage if self.total else None
        recorded = recorded_cost(t, self.stats)
        estimate = self.total.cost if self.total else None
        if recorded:
            cost = money_text(recorded["recorded"])
            cost_note = "recorded by %s; estimated %s from the transcript" % (self.harness, money_text(estimate))
        elif estimate is not None:
            cost, cost_note = money_text(estimate), "estimated at prices dated %s" % (self.prices.as_of or "unknown")
        else:
            cost = "n/a"
            unpriced = self.total.unpriced_models if self.total else []
            cost_note = "no price listed for %s" % ", ".join(unpriced) if unpriced else "no model requests recorded"
        failed = sum(1 for s in self.steps if s.is_error and s.permission != "reject")
        blocked = sum(1 for s in self.steps if s.permission == "reject")
        calls_note = ", ".join(p for p in (failed and "%d failed" % failed, blocked and "%d blocked" % blocked) if p)
        names = [short_name(a.name) for a in self.subs]
        agents_note = ", ".join(names[:3]) + (" and %d more" % (len(names) - 3) if len(names) > 3 else "")
        tiles = [
            ("Wall time", duration_text(wall), "%s active, the rest waiting for a person" % duration_text(active) if waited else ""),
            ("Tokens", _count(usage.tokens) if usage else "0",
             "plus %s read from cache" % _count(usage.cache_read) if usage and usage.cache_read else "none read from cache"),
            ("Cost", cost, cost_note),
            ("Tool calls", _count(len(self.steps)), calls_note or "none failed"),
            ("Sub-agents", _count(len(self.subs)), agents_note or "none used"),
        ]
        return h('<section id="glance"><h2 class="sr">At a glance</h2><ul class="tiles">%s</ul></section>', _all(
            h('<li class="tile"><span class="lab">%s</span> <span class="fig">%s</span> <span class="sub">%s</span></li>',
              label, figure, note) for label, figure, note in tiles))

    # -- 3. what happened ----------------------------------------------------------

    def _story(self) -> Html:
        narration = self.trace.narration if isinstance(self.trace.narration, dict) else {}
        story = narration.get("story")
        if isinstance(story, str) and story.strip():
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", story) if p.strip()]
            body = h('<div class="story">%s</div><p class="quiet">Told by the session\'s own model.</p>',
                     _all(h("<p>%s</p>", p) for p in paragraphs))
        else:
            body = Html('<p class="quiet">This session was not narrated, so there is no story to tell here. '
                        'Everything on this page comes from what the transcript recorded.</p>')
        return h('<section id="what-happened"><h2>What happened</h2>%s</section>', body)

    # -- 4. evidence -----------------------------------------------------------------

    def _chip(self, calm: bool, quiet: str, flagged: str = "", links: Sequence[Tuple[str, str]] = (),
              total: Optional[int] = None) -> Html:
        """One signal. A flagged chip links to what is behind it: the first few, then a count of the rest."""
        if calm:
            return h('<li class="chip ok">%s<span>%s</span></li>', _icon("ok"), quiet)
        shown = [h('<a href="#%s">%s</a>', anchor, text) for anchor, text in links[:LINKS_PER_CHIP]]
        rest = (len(links) if total is None else max(total, len(links))) - len(shown)
        if shown and rest > 0:
            shown.append(h("<span>and %s more</span>", _count(rest)))
        return h('<li class="chip flag">%s<span>%s</span> %s</li>', _icon("flag"), flagged, _all(shown, " "))

    def _to_steps(self, steps: Iterable[Step]) -> List[Tuple[str, str]]:
        return [(self.step_anchor[s.id], s.id) for s in steps if s.id in self.step_anchor]

    def _to_events(self, kind: str) -> List[Tuple[str, str]]:
        return [(e["id"], self.at(e["ts"]) or "see it") for e in self.events if e["kind"] == kind]

    def _repeated(self) -> List[Step]:
        """The first of each call that one actor made three or more times with the same input."""
        first = []
        for actor in self.trace.actors.values():
            same: Dict[Tuple[str, str], List[Step]] = {}
            for s in actor.steps:
                same.setdefault(repeat_key(s), []).append(s)
            first.extend(group[0] for group in same.values() if len(group) >= 3)
        return first

    def _evidence(self) -> Html:
        sig = self.signals
        if sig.expected_agent is None:
            agent = self._chip(True, "No particular agent expected")
        else:
            agent = self._chip(bool(sig.expected_agent_invoked), "Expected agent %s was invoked" % sig.expected_agent,
                               "Expected agent %s was not invoked" % sig.expected_agent)
        unfinished = [(self.agent_anchor[a.key], a.key) for a in self.subs if a.finished is False]
        chips = [
            self._chip(sig.ended_normally, "Ended normally", "Did not end normally: %s" % sig.ending),
            self._chip(not sig.api_errors, "No failed model requests", _n(sig.api_errors, "failed model request"),
                       self._to_events("api")),
            self._chip(not sig.tool_errors, "No tool errors", _n(sig.tool_errors, "tool error"),
                       self._to_steps(s for s in self.steps if s.is_error)),
            self._chip(not sig.denials, "No permission denials", _n(sig.denials, "permission denial"),
                       self._to_steps(s for s in self.steps if s.permission == "reject")),
            self._chip(not sig.writes, "No write calls detected", _n(sig.writes, "write call"),
                       self._to_steps(self.by_id[i] for i in sig.write_examples if i in self.by_id), sig.writes),
            agent,
            self._chip(not sig.repeated_calls, "No repeated calls",
                       "%s made 3 or more times" % _n(sig.repeated_calls, "call"), self._to_steps(self._repeated())),
            self._chip(not sig.compactions, "No compactions", _n(sig.compactions, "compaction"),
                       self._to_events("compact")),
            self._chip(not sig.unfinished_agents, "No unfinished sub-agents",
                       "%s did not finish" % _n(sig.unfinished_agents, "sub-agent"), unfinished),
        ]
        claim = EMPTY
        if sig.self_reported:
            narration = self.trace.narration if isinstance(self.trace.narration, dict) else {}
            outcome = narration.get("outcome") if isinstance(narration.get("outcome"), dict) else {}
            why = outcome.get("why")
            claim = h('<p class="claim">The model reported its own outcome as <strong>%s</strong>%s '
                      '<span class="quiet">That is its word, not evidence.</span></p>',
                      sig.self_reported, h(": %s.", why.rstrip(".")) if isinstance(why, str) and why.strip() else ".")
        return h('<section id="evidence"><h2>Evidence</h2><p class="lede">Counted from the transcript, never from '
                 'what the model said about its own work.</p><ul class="chips">%s</ul>%s</section>', _all(chips), claim)

    # -- 5. final answer ---------------------------------------------------------------

    def _final_answer(self) -> Html:
        answer = self.trace.final_answer.strip()
        start, rest = opening(answer, ANSWER_OPENING)
        if not answer:
            body = Html('<p class="quiet">No final answer was recorded: the session wrote no closing text.</p>')
        elif len(answer) <= ANSWER_WHOLE or not rest:
            body = h('<div class="answer"><div class="md">%s</div></div>', markdown(answer))
        else:
            sections = outline(rest)
            if sections:
                more = len(sections) - SECTIONS_NAMED
                covers = "goes on to cover: %s%s." % (", ".join(sections[:SECTIONS_NAMED]),
                                                      " and %s" % _n(more, "more section") if more > 0 else "")
            else:
                covers = "runs to %s." % _n(answer.count("\n") + 1, "line")
            body = h(
                '<div class="answer"><div class="md tldr">%s</div>'
                '<p class="covers quiet">The answer opens this way and %s</p>'
                '<details class="full"><summary class="button"><span class="closed">Show the full answer, '
                '%s characters</span><span class="opened">Hide the full answer</span></summary>'
                '<div class="md">%s</div></details></div>',
                markdown(start), covers, _count(len(answer)), markdown(answer))
        failure = final_failure(self.trace)
        cut_short = EMPTY
        if failure is not None:
            event = next((e for e in self.events if e["kind"] == "api" and e["actor"] == "main"
                          and e["ts"] == failure.get("ts")), None)
            cut_short = h(
                '<p class="flagged">%s<span>The session\'s last model request failed: %s%s%s</span></p>', _icon("flag"),
                str(failure.get("text") or "no message recorded").rstrip(".") + ".",
                h(' <a href="#%s">See it among the steps.</a>', event["id"]) if event else EMPTY,
                " Below is the last thing the model wrote before that." if answer else "")
        elif self.signals.ending:
            # Cut short some other way. The last text on record was written mid-work, or before the last prompt.
            cut_short = h(
                '<p class="flagged">%s<span>The session did not end normally: %s.%s</span></p>', _icon("flag"),
                self.signals.ending,
                " Below is the last thing the model wrote before that, which may not be its answer." if answer else "")
        return h('<section id="final-answer"><h2>Final answer</h2>%s%s</section>', cut_short, body)

    # -- 6. timeline -------------------------------------------------------------------

    def _bar(self, bar: Dict[str, Any], scale: _Scale, row: int) -> Html:
        anchor = self.step_anchor.get(bar["id"])
        if anchor is None:
            return EMPTY
        step = self.by_id[bar["id"]]
        left, right = scale.x(bar["t0"]), scale.x(bar["t1"])
        label = "%s %s, %s, at %s, took %s%s" % (
            step.id, step.tool, describe(step), offset_text(bar["t0"]), duration_text(bar["t1"] - bar["t0"]),
            ", failed" if bar.get("error") else "")
        return h('<a class="bar%s" href="#%s" data-step="%s" style="left:%s%%;width:%s%%;--row:%s" aria-label="%s">%s</a>',
                 " err" if bar.get("error") else "", anchor, bar["id"], _pct(left), _pct(max(0.0, right - left)), row,
                 label, Html('<span class="errmark"></span>') if bar.get("error") else EMPTY)

    def _timeline(self) -> Html:
        lanes = [lane for lane in self.tl.get("lanes") or [] if isinstance(lane, dict)]
        if not any(lane.get("bars") for lane in lanes):
            return Html('<section id="timeline"><h2>Timeline</h2><p class="quiet">Nothing to draw: no call in this '
                        'session has both a start and an end time.</p></section>')
        scale = _Scale(float(self.tl.get("end") or 0.0), self.tl.get("idle") or [])
        labels = scale.labels()
        under = [h('<span class="gridline" style="left:%s%%"></span>', _pct(x)) for x, _, kind in labels if kind == "tick"]
        folds = [p for p in scale.pieces if p[4]]
        for t0, t1, x0, x1, _ in folds:
            under.append(h('<span class="fold" style="left:%s%%;width:%s%%" title="%s with nothing happening, folded"></span>',
                           _pct(x0), _pct(x1 - x0), duration_text(t1 - t0)))

        rows_html = []
        prompts = [t for t in self.tl.get("turns") or [] if t.get("kind") in HUMAN_TURNS]
        if len(prompts) > 1:
            placed: List[Dict[str, Any]] = []  # marks that would run into each other become one
            for turn in prompts:
                number = self.prompt_no.get(turn["index"])
                mark = _mark([{"turn": turn, "x": scale.x(turn["t"]), "number": number,
                               "name": "Prompt %d" % number if number else TURN_KINDS.get(turn["kind"], "Turn"),
                               "sign": str(number) if number else "/" if turn["kind"] == "command" else "$"}])
                under.append(h('<span class="pline" style="left:%s%%"></span>', _pct(mark["spots"][0]["x"])))
                while placed and mark["x"] - mark["half"] < placed[-1]["x"] + placed[-1]["half"]:
                    mark = _mark(placed.pop()["spots"] + mark["spots"])
                placed.append(mark)
            marks = []
            for mark in placed:
                spots = mark["spots"]
                first, last = spots[0]["turn"], spots[-1]["turn"]
                label = "%s at %s" % (spots[0]["name"], offset_text(first["t"])) if len(spots) == 1 else \
                    "%d turns close together, %s to %s: %s" % (len(spots), offset_text(first["t"]), offset_text(last["t"]),
                                                               ", ".join(spot["name"] for spot in spots))
                marks.append(h('<a class="pmark%s" href="#t-%s" style="left:%s%%" aria-label="%s">%s</a>',
                               " many" if len(spots) > 1 else "", first["index"], _pct(mark["x"]), label, mark["sign"]))
            rows_html.append(h('<div class="prow"><div class="who">Prompts</div><div class="track">%s</div></div>', _all(marks)))

        any_error = False
        for lane in lanes:
            actor = self.trace.actors.get(lane.get("key"))
            bars = lane.get("bars") or []
            rows = _rows(bars)
            any_error = any_error or any(b.get("error") for b in bars)
            life = EMPTY
            if lane.get("span"):
                x0, x1 = scale.x(lane["span"][0]), scale.x(lane["span"][1])
                life = h('<span class="life" style="left:%s%%;width:%s%%"></span>', _pct(x0), _pct(max(0.0, x1 - x0)))
            rows_html.append(h(
                '<div class="lane %s" style="--rows:%s"><div class="who">%s</div><div class="track">%s%s</div></div>',
                "sub" if actor is not None and actor.kind != "main" else "main", max(rows.values(), default=0) + 1,
                self.who_html(actor) if actor is not None else lane.get("label", ""),
                life, _all(self._bar(bar, scale, rows[bar["id"]]) for bar in bars)))

        ticks = _all(h('<span class="tick%s" style="left:%s%%">%s</span>',
                       (" gap" if kind == "gap" else "") + (" start" if x < 3 else " end" if x > 97 else ""), _pct(x), text)
                     for x, text, kind in labels)
        legend = [Html('<li><span class="sw"></span>Main session</li>')]
        if self.subs:
            legend.append(Html('<li><span class="sw sub"></span>Sub-agent</li>'))
        if any_error:
            legend.append(Html('<li><span class="sw err"><span class="errmark"></span></span>Error</li>'))
        if len(prompts) > 1:
            legend.append(Html('<li><span class="pmark still">1</span>Prompt</li>'))
        if folds:
            legend.append(Html('<li><span class="sw gapsw"></span>Waiting for a person, folded</li>'))
        return h(
            '<section id="timeline"><h2>Timeline</h2><p class="lede">One bar per tool call, placed by when it ran. '
            'A bar leads to its step below.</p><a class="skip" href="#steps">Skip the timeline</a>'
            '<div class="tape" role="group" aria-label="Timeline of tool calls"><ul class="legend">%s</ul>'
            '<div class="plot"><div class="under" aria-hidden="true">%s</div>%s'
            '<div class="axis"><div class="who"></div><div class="track">%s</div></div></div></div></section>',
            _all(legend), _all(under), _all(rows_html), ticks)

    def _data(self) -> Html:
        steps = {}
        for actor in self.trace.actors.values():
            for s in actor.steps:
                if s.started is not None and s.ended is not None:
                    steps[s.id] = {
                        "tool": s.tool, "what": describe(s),
                        "why": s.purpose if s.purpose_source != "inferred" else "", "got": s.outcome,
                        "at": self.at(s.started), "took": duration_text(s.duration), "who": self.who(actor)}
        return _script_json({"steps": steps})

    # -- 7. steps ----------------------------------------------------------------------

    def _note(self, label: str, text: str, source: str) -> Html:
        word, meaning = SOURCES.get(source, (source, ""))
        tag = h(' <span class="src" title="%s">%s</span>', meaning, word) if word else EMPTY
        return h('<div class="noterow"><span class="nk">%s</span> <span class="nv">%s%s</span></div>', label, text, tag)

    def _marks(self, s: Step) -> Html:
        marks = []
        if s.permission == "reject":
            marks.append(h('<span class="mark bad">%sBlocked</span>', _icon("x")))
        elif s.is_error:
            marks.append(h('<span class="mark bad">%sError</span>', _icon("x")))
        if s.interrupted:
            marks.append(h('<span class="mark bad">%sInterrupted</span>', _icon("flag")))
        if s.ended is None:
            marks.append(h('<span class="mark bad">%sNo result</span>', _icon("flag")))
        elif s.background:
            marks.append(Html('<span class="mark">Background</span>'))
        return _all(marks, " ")

    def _input_box(self, s: Step) -> Html:
        given = s.input if isinstance(s.input, dict) else {"value": s.input}
        if not given:
            return EMPTY
        fields = []
        for key, value in given.items():
            text = value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False, default=str)
            fields.append(h('<div class="fk">%s</div><pre>%s</pre>', key, _clip(text)))
        return h('<details class="box"><summary>Input</summary>%s</details>', _all(fields))

    def _result_box(self, s: Step) -> Html:
        if s.ended is None or not s.result_text:
            return EMPTY
        size = size_text(s.result_bytes or len(s.result_text.encode("utf-8", errors="replace")))
        if s.result_truncated:
            return h('<details class="box"><summary>Result, %s, shortened</summary><p class="quiet">The whole result was '
                     '%s. Its start and its end are shown; the middle was left out when the transcript was read.</p>'
                     '<pre>%s</pre></details>', size, size, s.result_text)
        return h('<details class="box"><summary>Result, %s</summary><pre>%s</pre></details>', size, s.result_text)

    def _step(self, s: Step, seen: frozenset) -> Html:
        notes = []
        if s.purpose and s.purpose_source != "inferred":
            notes.append(self._note("Why", s.purpose, s.purpose_source))
        if s.outcome:
            notes.append(self._note("Got", s.outcome, s.outcome_source))
        child = self.trace.actors.get(s.child_actor) if s.child_actor else None
        nested = self._agent(child, seen | {child.key}) if child is not None and child.key not in seen else EMPTY
        tool = s.tool.rsplit("__", 1)[-1] if s.tool.startswith("mcp__") else s.tool
        return h(
            '<li class="step" id="%s"><div class="line"><span class="when">%s</span> <span class="sid">%s</span> '
            '<span class="tool" title="%s">%s</span> <span class="what%s">%s</span> <span class="marks">%s</span> '
            '<span class="took">%s</span></div><div class="notes">%s</div><div class="boxes">%s%s</div>%s</li>',
            self.step_anchor[s.id], self.at(s.started), s.id, s.tool, tool, " cmd" if shell_commands(s) else "",
            describe(s), self._marks(s), duration_text(s.duration) if s.duration is not None else "",
            _all(notes), self._input_box(s), self._result_box(s), nested)

    def _event(self, event: Dict[str, Any]) -> Html:
        when = self.at(event["ts"])
        if event["kind"] == "api":
            return h('<li class="event bad" id="%s"><span class="when">%s</span> <span class="ek">%sModel request failed</span> '
                     '<span class="ev">%s%s</span></li>', event["id"], when, _icon("x"), event["text"] or "No message recorded",
                     h(' <span class="src">%s</span>', event["code"]) if event["code"] else EMPTY)
        how = {"auto": "automatically", "manual": "on request"}.get(event["trigger"], event["trigger"])
        before, after = event["before"], event["after"]
        sizes = "from %s to %s tokens" % (_count(before), _count(after)) \
            if isinstance(before, int) and isinstance(after, int) else ""
        return h('<li class="event" id="%s"><span class="when">%s</span> <span class="ek">Context compacted</span> '
                 '<span class="ev">%s</span></li>', event["id"], when, ", ".join(p for p in (how, sizes) if p))

    def _items(self, steps: Sequence[Step], events: Sequence[Dict[str, Any]], seen: frozenset) -> Html:
        """Steps in order, with each event placed before the first step that began after it."""
        waiting = list(events)
        out = []
        for s in steps:
            while waiting and waiting[0]["ts"] is not None and s.started is not None and waiting[0]["ts"] < s.started:
                out.append(self._event(waiting.pop(0)))
            out.append(self._step(s, seen))
        out.extend(self._event(e) for e in waiting)
        return h('<ol class="steps">%s</ol>', _all(out)) if out else EMPTY

    def _agent(self, actor: Actor, seen: frozenset) -> Html:
        row = self.rows.get(actor.key)
        facts = [_n(len(actor.steps), "step")]
        if row is not None:
            facts += [duration_text(row.wall_s), "%s tokens" % _count(row.usage.tokens),
                      money_text(row.cost) if row.cost is not None else "cost n/a"]
        if actor.background:
            facts.append("ran in the background")
        if actor.finished is False:
            facts.append("did not finish")
        events = [e for e in self.events if e["actor"] == actor.key]
        asked = h('<div class="said"><div class="nk">Asked</div>%s</div>', _collapsed(actor.prompt, PROMPT_CAP)) \
            if actor.prompt.strip() else EMPTY
        returned = h('<div class="said"><div class="nk">Returned</div>%s</div>', _collapsed(actor.final_text, PROMPT_CAP)) \
            if actor.final_text.strip() else EMPTY
        return h(
            '<details class="agent" id="%s" open><summary>%s <span class="adesc">%s</span> %s</summary>'
            '<div class="inner">%s%s%s</div></details>',
            self.agent_anchor[actor.key], self.who_html(actor), actor.description,
            _all((h('<span class="fact">%s</span>', f) for f in facts), " "), asked,
            self._items(actor.steps, events, seen) or Html('<p class="quiet">No tool calls.</p>'), returned)

    def _turn_at(self, ts: Optional[float]) -> int:
        """The turn an event belongs to: the last one that had begun. -1 when it came before them all."""
        turns = self.trace.turns
        if ts is None:
            return turns[-1].index if turns else -1
        begun = [t.index for t in turns if t.ts is not None and t.ts <= ts]
        return begun[-1] if begun else -1

    def _turn(self, anchor: str, head: Html, steps: Sequence[Step], events: Sequence[Dict[str, Any]]) -> Html:
        body = self._items(steps, events, frozenset()) or Html('<p class="quiet">No tool calls in this turn.</p>')
        return h('<section class="turn" id="%s"><header class="turnhead">%s</header>%s</section>', anchor, head, body)

    def _turn_head(self, turn: Turn) -> Html:
        kind = TURN_KINDS.get(turn.kind, turn.kind or "Turn")
        if turn.index in self.prompt_no:
            kind = "%s %d" % (kind, self.prompt_no[turn.index])
        took = "took %s" % duration_text(turn.duration_ms / 1000.0) if _number(turn.duration_ms) is not None else ""
        return h('<h3>%s <span class="when">%s</span> <span class="took">%s</span></h3>%s', kind, self.at(turn.ts), took,
                 _collapsed(turn.prompt, PROMPT_CAP, "cmd" if turn.kind in ("command", "bash") else ""))

    def _steps(self) -> Html:
        turns = self.trace.turns
        known = {t.index for t in turns}
        by_turn: Dict[int, List[Step]] = {}
        for s in (self.main.steps if self.main else []):
            by_turn.setdefault(s.turn if s.turn in known else -1, []).append(s)
        events: Dict[int, List[Dict[str, Any]]] = {}
        for event in self.events:
            if event["actor"] == "main":
                events.setdefault(self._turn_at(event["ts"]), []).append(event)

        sections = []
        if by_turn.get(-1) or events.get(-1):
            sections.append(self._turn(
                "t-before", Html('<h3>Before the first prompt</h3><p class="quiet">Recorded before any prompt in this '
                                 'transcript, as happens when a session is resumed.</p>'),
                by_turn.get(-1, []), events.get(-1, [])))
        for turn in turns:
            sections.append(self._turn("t-%d" % turn.index, self._turn_head(turn),
                                       by_turn.get(turn.index, []), events.get(turn.index, [])))
        linked = {s.child_actor for s in self.steps if s.child_actor}
        loose = [a for a in self.subs if a.key not in linked]
        if loose:
            sections.append(h(
                '<section class="turn" id="t-unlinked"><header class="turnhead"><h3>Sub-agents with no matching call</h3>'
                '<p class="quiet">Their transcripts are on disk, but no call in this session leads to them.</p></header>%s</section>',
                _all(self._agent(a, frozenset([a.key])) for a in loose)))
        if not sections:
            sections.append(Html('<p class="quiet">No tool calls were recorded in this session.</p>'))
        return h(
            '<section id="steps"><h2>Steps</h2><p class="lede">Every tool call in order, under the prompt it followed. '
            '<em>Why</em> and <em>Got</em> say where their words come from: <span class="src">recorded</span> was written by '
            'the model on the call itself, <span class="src">said</span> is the last thing it wrote before the call, and '
            '<span class="src">inferred</span> was worked out here from the call and its result.</p>%s</section>',
            _all(sections))

    # -- 8. telemetry ------------------------------------------------------------------

    def _scope_row(self, row: ScopeStats) -> Html:
        actor = self.trace.actors.get(row.key)
        if row.key == "total":
            label: Any = "Total"
        else:
            label = h('%s<span class="sub2">%s</span>', self.who_html(actor) if actor is not None else row.label,
                      ", ".join(row.models))
        wall: Any = duration_text(row.wall_s)
        if row.idle_s >= 1:
            wall = h('%s<span class="sub2">%s waiting</span>', wall, duration_text(row.idle_s))
        u = row.usage
        cells = [wall, duration_text(row.model_s), duration_text(row.tool_s), _count(row.api_calls), _count(row.tool_calls),
                 _count(u.input), _count(u.output), _count(u.cache_write_5m + u.cache_write_1h), _count(u.cache_read),
                 money_text(row.cost)]
        return h('<tr%s><th scope="row">%s</th>%s</tr>', Html(' class="total"') if row.key == "total" else EMPTY, label,
                 _all(h("<td>%s</td>", cell) for cell in cells))

    def _recorded_table(self) -> Html:
        cost = self.trace.harness_cost if isinstance(self.trace.harness_cost, dict) else {}
        models = cost.get("models") if isinstance(cost.get("models"), dict) else {}
        if not models:
            return EMPTY
        rows = []
        for name, u in models.items():
            u = u if isinstance(u, dict) else {}
            write = (_number(u.get("cache_write_5m")) or 0) + (_number(u.get("cache_write_1h")) or 0)
            rows.append(h('<tr><th scope="row">%s</th><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>', name,
                          _count(_number(u.get("input")) or 0), _count(_number(u.get("output")) or 0), _count(write),
                          _count(_number(u.get("cache_read")) or 0), money_text(_number(u.get("cost_usd")))))
        rows.append(h('<tr class="total"><th scope="row">All models</th><td></td><td></td><td></td><td></td><td>%s</td></tr>',
                      money_text(_number(cost.get("total_usd")))))
        return h(
            '<h3>What %s recorded, by model</h3><p class="lede">Its own running total for the session. It includes model '
            'requests that are never written to the transcript, which is why a model can appear here and nowhere above.</p>'
            '<div class="scroll"><table><thead><tr><th scope="col">Model</th><th scope="col">Input</th><th scope="col">Output</th>'
            '<th scope="col">Cache write</th><th scope="col">Cache read</th><th scope="col">Recorded cost</th></tr></thead>'
            '<tbody>%s</tbody></table></div>', self.harness, _all(rows))

    def _telemetry(self) -> Html:
        head = ("Scope", "Wall time", "Model time", "Tool time", "API calls", "Tool calls", "Input", "Output",
                "Cache write", "Cache read", "Est. cost")
        notes = [
            Html("<li><strong>Time.</strong> Tool time is the time spent inside tool calls, with calls that overlap counted "
                 "once. Model time is what is left of a scope's wall time after its tool time and any time spent waiting "
                 "for the next prompt.</li>"),
            Html("<li><strong>Tokens.</strong> Each model request is counted once. Input leaves out tokens served from the "
                 "cache; those are in the cache read column.</li>"),
            h("<li><strong>Cost.</strong> Est. cost is an estimate: the tokens above at the prices in the table dated %s "
              "(%s). Prices change, so a session rendered again later is priced at the table in use then.</li>",
              self.prices.as_of or "unknown", self.prices.source or "no source given"),
        ]
        recorded = recorded_cost(self.trace, self.stats)
        if recorded:
            notes.append(h(
                "<li><strong>Recorded cost.</strong> %s itself recorded %s for this session. That total also counts model "
                "requests it does not write to the transcript (permission checks, titles, summaries), so it is normally "
                "the higher of the two.</li>", self.harness, money_text(recorded["recorded"])))
            if recorded["far_apart"]:
                reason = (
                    "The recorded total is the higher one: either much of the spend was on requests outside the "
                    "transcript, or the models cost more when the session ran than the price table says now."
                    if recorded["gap"] > 0 else
                    "The estimate is the higher one: either the total was last written before the session's final "
                    "requests, as happens when a session is still running or was cut short, or the price table lists "
                    "higher prices than applied when the session ran.")
                notes.append(h('<li class="flagged">%s<span>The recorded total and the estimate differ by %s%%. %s</span></li>',
                               _icon("flag"), int(round(abs(recorded["gap"]) / recorded["recorded"] * 100)), reason))
            if isinstance(self.trace.harness_cost, dict) and self.trace.harness_cost.get("unknown_model_cost"):
                notes.append(h('<li class="flagged">%s<span>%s marked its own total as incomplete: it had no price for one '
                               "of the models.</span></li>", _icon("flag"), self.harness))
        unpriced = self.total.unpriced_models if self.total else []
        if unpriced:
            notes.append(h('<li class="flagged">%s<span>No price is listed for %s, so every scope that used %s shows n/a. '
                           "Add the model to the price table to price it.</span></li>", _icon("flag"), ", ".join(unpriced),
                           "it" if len(unpriced) == 1 else "them"))
        return h(
            '<section id="telemetry"><h2>Telemetry</h2><div class="scroll"><table><thead><tr>%s</tr></thead>'
            '<tbody>%s</tbody></table></div><ul class="method">%s</ul>%s</section>',
            _all(h('<th scope="col">%s</th>', name) for name in head), _all(self._scope_row(row) for row in self.stats),
            _all(notes), self._recorded_table())

    # -- 9. footer -----------------------------------------------------------------------

    def _footer(self) -> Html:
        t = self.trace
        facts = [("Session id", t.session_id), ("Transcript", t.source_path), ("Working directory", t.cwd),
                 ("Branch", t.git_branch), ("%s version" % self.harness, t.version), ("Entry point", t.entrypoint)]
        if self.redactions is None:
            redacted = h('<p class="flagged">%s<span>Redaction was turned off for this page. It may hold secrets: check '
                         "before sharing or committing it.</span></p>", _icon("flag"))
        elif self.redactions:
            redacted = h("<p>%s replaced with a [redacted] marker before this page was written.</p>",
                         "1 secret-looking value was" if self.redactions == 1
                         else "%s secret-looking values were" % _count(self.redactions))
        else:
            redacted = Html("<p>Nothing was redacted: no secret-looking values were found.</p>")
        notes = h('<h3>Parser notes</h3><ul>%s</ul>', _all(h("<li>%s</li>", n) for n in t.notes)) if t.notes else EMPTY
        return h(
            '<footer class="wrap foot"><dl class="facts">%s</dl><p>Built by debrief %s from the transcript alone. No model '
            "was called and nothing was sent anywhere.</p>%s%s</footer>",
            _all(h("<div><dt>%s</dt><dd>%s</dd></div>", label, value) for label, value in facts if value),
            __version__, redacted, notes)

    # -- the whole page ------------------------------------------------------------------

    def page(self) -> Html:
        title = self.trace.title.strip() or "Untitled session"
        return _all([
            Html('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                 '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                 '<meta name="color-scheme" content="light dark">\n'),
            h('<meta name="generator" content="debrief %s">\n<title>Debrief: %s</title>\n', __version__, title),
            Html("<style>" + _CSS + "</style>\n</head>\n<body>\n" + _ICONS + "\n"),
            self._masthead(), Html('\n<main class="wrap">\n'),
            _all([self._tiles(), self._story(), self._evidence(), self._final_answer(), self._timeline(),
                  self._steps(), self._telemetry()], "\n"),
            Html("\n</main>\n"), self._footer(),
            Html('\n<div id="tip" class="tip" role="status" hidden></div>\n'
                 '<script type="application/json" id="debrief-data">'), self._data(),
            Html("</script>\n<script>" + _JS + "</script>\n</body>\n</html>\n"),
        ])


def render_report(trace: Trace, stats: List[ScopeStats], tl: Dict[str, Any], signals: Signals, verdict: Verdict,
                  prices: PriceTable, redactions: Optional[int] = 0) -> str:
    """The whole report as one HTML document. Pass redactions=None when redaction was turned off."""
    return str(_Report(trace, stats, tl, signals, verdict, prices, redactions).page())


# -- constant parts of the page ------------------------------------------------

_ICONS = (
    '<svg class="defs" aria-hidden="true" focusable="false">'
    '<symbol id="i-ok" viewBox="0 0 16 16"><path d="M3 8.6l3.2 3.2L13 4.6" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></symbol>'
    '<symbol id="i-flag" viewBox="0 0 16 16"><path d="M8 2.2L14.6 13.5H1.4z" fill="none" stroke="currentColor" '
    'stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.4v3.4M8 11.5v.3" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round"/></symbol>'
    '<symbol id="i-x" viewBox="0 0 16 16"><path d="M4 4l8 8M12 4l-8 8" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round"/></symbol></svg>'
)

_LIGHT = (
    "--page:#f3f5f7;--panel:#ffffff;--ink:#18222d;--ink2:#566473;--rule:#dde3e9;--rule2:#b9c3cd;--code:#eef1f4;"
    "--mark:#fff1bd;--main:#257de0;--sub:#f47230;--good-ink:#006c10;--warn-ink:#7a5200;--bad-ink:#b3261e;"
    "--band:#16202b;--band-ink:#f3f6f9;--band-ink2:#a9b6c3;--band-rule:#2e3c4a;"
)
_DARK = (
    "--page:#0f151b;--panel:#161d24;--ink:#e7edf3;--ink2:#9aa8b5;--rule:#27323d;--rule2:#3d4a57;--code:#10161c;"
    "--mark:#3d3410;--main:#338ced;--sub:#e76624;--good-ink:#53c556;--warn-ink:#fbb315;--bad-ink:#f0787a;"
    "--band:#1b2733;--band-ink:#f3f6f9;--band-ink2:#a9b6c3;--band-rule:#33424f;"
)

_CSS = (
    ":root{color-scheme:light dark;" + _LIGHT +
    "--good:#0aac23;--warn:#fbb315;--bad:#dc3c3d;--who:12rem;"
    '--sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;'
    '--head:"Avenir Next Condensed","Roboto Condensed","Segoe UI",system-ui,sans-serif;'
    '--mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace}'
    '@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){' + _DARK + "}}"
    ':root[data-theme="dark"]{' + _DARK + "}"
    """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 var(--sans)}
.wrap{max-width:70rem;margin:0 auto;padding:0 1.5rem}
h1,h2,h3{font-family:var(--head);font-weight:600;line-height:1.2;margin:0}
a{color:inherit;text-underline-offset:2px}
:focus-visible{outline:2px solid var(--main);outline-offset:2px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.defs{position:absolute;width:0;height:0;overflow:hidden}
.ico{width:1em;height:1em;flex:none;vertical-align:-.125em}
.quiet,.lede{color:var(--ink2)}
.lede{margin:.15rem 0 .8rem;max-width:46rem}
.key{display:inline-block;padding:0 .35rem;border:1px solid var(--rule2);border-radius:3px;font-size:.8rem;font-weight:600;font-variant-numeric:tabular-nums}
.src{margin-left:.35rem;color:var(--ink2);font-size:.75rem;white-space:nowrap}
.lede .src{display:inline-block;margin:0;padding:0 .3rem;border:1px solid var(--rule2);border-radius:3px}
.prose{white-space:pre-wrap;overflow-wrap:anywhere;max-width:50rem}
.md{overflow-wrap:anywhere}
.md>*{margin:0 0 .65rem;max-width:50rem}
.md>.tablewrap,.md>pre{max-width:none}
.md>:last-child{margin-bottom:0}
.md h3,.md h4{margin-top:1.1rem;font-family:var(--head);font-weight:600;font-size:1.1rem;line-height:1.25}
.md h4{font-size:1rem}
.md>:first-child{margin-top:0}
.md ul,.md ol{padding-left:1.4rem}
.md li{margin:.15rem 0}
.md li.in1{margin-left:1.3rem}
.md li.in2{margin-left:2.6rem}
.md li.in3{margin-left:3.9rem}
.md code{padding:.05em .3em;border-radius:3px;background:var(--code);font:.88em var(--mono)}
.md pre{max-height:none;white-space:pre;overflow-wrap:normal}
.md pre code{padding:0;background:none;font:inherit}
.md blockquote{margin-left:0;padding-left:.8rem;border-left:2px solid var(--rule2);color:var(--ink2)}
.md hr{border:0;border-top:1px solid var(--rule)}
.tablewrap{overflow-x:auto}
.md table{border-collapse:collapse;font-size:.9rem}
.md th,.md td{padding:.3rem .9rem .3rem 0;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top;white-space:normal}
.md th{border-bottom-color:var(--rule2);color:var(--ink2);font-weight:600}
.covers{margin:.6rem 0 0;font-size:.9rem;max-width:50rem}
.full{margin-top:.7rem}
.full[open]>.md{margin-top:.9rem;padding-top:.9rem;border-top:1px solid var(--rule)}
summary.button{display:inline-block;padding:.3rem .8rem;border:1px solid var(--rule2);border-radius:6px;background:var(--panel);color:var(--ink);font-size:.88rem;font-weight:600;list-style:none}
summary.button::-webkit-details-marker{display:none}
summary.button:hover{border-color:var(--ink2)}
summary.button .opened,details[open]>summary.button .closed{display:none}
details[open]>summary.button .opened{display:inline}
.cmd{font-family:var(--mono);font-size:.86rem}
summary{cursor:pointer}
.clip{display:flex;flex-direction:column;align-items:flex-start}
.clip>details{order:2;margin-top:.4rem;max-width:100%}
.clip>details[open]{order:0;margin:0}
.clip>details[open]+.preview{display:none}
.clip summary{color:var(--ink2);font-size:.85rem}
.clip summary .opened{display:none}
.clip details[open] summary .opened{display:inline}
.clip details[open] summary .closed{display:none}
.clip details[open]>.prose{margin-top:.4rem}

.band{background:var(--band);color:var(--band-ink);padding:1.6rem 0 1.4rem}
.kicker{margin:0 0 .3rem;color:var(--band-ink2);font-size:.9rem}
.band h1{font-size:clamp(1.55rem,3.1vw,2.25rem);max-width:48rem;overflow-wrap:anywhere}
.verdict{display:inline-flex;align-items:baseline;gap:.45rem;margin:.9rem 0 0;padding:.3rem .7rem .3rem .55rem;border-radius:4px;background:var(--warn);color:#1c1400}
.verdict .ico{align-self:center}
.verdict.pass{background:var(--good);color:#031c08}
.verdict.fail{background:var(--bad);color:#fff}
.verdict .why{padding-left:.55rem;border-left:1px solid currentColor}
.facts{display:flex;flex-wrap:wrap;gap:.55rem 2.2rem;margin:1.2rem 0 0;padding-top:.9rem;border-top:1px solid var(--band-rule)}
.facts dt{color:var(--band-ink2);font-size:.8rem}
.facts dd{margin:0;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}

main>section{padding-top:1.9rem}
main>section>h2{font-size:1.4rem;margin-bottom:.45rem}
main h3{font-size:1.05rem}
#glance{padding-top:0}
.tiles{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));border-bottom:1px solid var(--rule2)}
.tile{display:flex;flex-direction:column;gap:.05rem;padding:1.05rem 1rem 1rem}
.tile:first-child{padding-left:0}
.tile+.tile{border-left:1px solid var(--rule)}
.tile .lab,.tile .sub{color:var(--ink2);font-size:.85rem}
.tile .fig{font-size:1.65rem;font-weight:600;line-height:1.2;letter-spacing:-.01em}

.story p{max-width:44rem;margin:0 0 .7rem;font-size:1.03rem}
.chips{list-style:none;margin:0;padding:0;display:flex;flex-wrap:wrap;gap:.45rem}
.chip{display:inline-flex;align-items:center;gap:.4rem;padding:.22rem .6rem .22rem .45rem;border:1px solid var(--rule);border-radius:4px;background:var(--panel);color:var(--ink2);font-size:.9rem}
.chip .ico{color:var(--good-ink)}
.chip.flag{border-color:var(--rule2);color:var(--ink);font-weight:500}
.chip.flag .ico{color:var(--warn-ink)}
.chip a{font-weight:400;font-variant-numeric:tabular-nums}
.claim{margin:.8rem 0 0;max-width:46rem}
.answer{padding-left:1rem;border-left:3px solid var(--rule2)}

.skip{position:absolute;left:-999rem}
.skip:focus{position:static}
.tape{padding:.85rem 1rem .5rem;border:1px solid var(--rule);border-radius:6px;background:var(--panel);overflow-x:auto}
.legend{list-style:none;display:flex;flex-wrap:wrap;gap:.3rem 1.2rem;margin:0 0 .7rem;padding:0;color:var(--ink2);font-size:.85rem;position:sticky;left:0;width:fit-content;max-width:100%}
.legend li{display:inline-flex;align-items:center;gap:.4rem}
.sw{position:relative;flex:none;width:14px;height:10px;border-radius:3px;background:var(--main)}
.sw.sub{background:var(--sub)}
.sw.err{background:var(--bad)}
.sw.gapsw{background:var(--page);border:1px solid var(--rule2);border-top:0;border-bottom:0;border-radius:0}
.plot{position:relative;min-width:62rem;padding-right:8px}
.under{position:absolute;left:var(--who);right:8px;top:0;bottom:1.7rem;pointer-events:none}
.gridline,.pline{position:absolute;top:0;bottom:0;width:1px;background:var(--rule)}
.pline{background:var(--rule2)}
.fold{position:absolute;top:0;bottom:0;background:var(--page);border-left:1px solid var(--rule2);border-right:1px solid var(--rule2)}
.lane,.prow,.axis{position:relative;display:grid;grid-template-columns:var(--who) minmax(0,1fr);align-items:center}
.lane{align-items:start}
.who{padding-right:.75rem;font-size:.9rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lane .who{padding-top:.15rem}
.tape .who{position:sticky;left:0;z-index:2;background:var(--panel)}
.prow .who,.axis .who{color:var(--ink2);font-size:.85rem}
.track{position:relative;height:calc(var(--rows,1)*14px + 14px)}
.prow .track{height:24px}
.life{position:absolute;top:11px;height:2px;border-radius:1px;background:var(--rule2)}
.bar{position:absolute;top:calc(7px + var(--row,0)*14px);height:10px;min-width:3px;border-radius:3px;background:var(--main);box-shadow:0 0 0 1px var(--panel)}
.lane.sub .bar{background:var(--sub)}
.lane .bar.err{background:var(--bad)}
.bar:hover,.bar.hot,.bar:focus-visible{z-index:2;outline:2px solid var(--ink);outline-offset:1px}
.errmark{position:absolute;left:50%;top:-6px;margin-left:-4px;border:4px solid transparent;border-top:5px solid var(--bad);border-bottom:0}
.pmark{position:absolute;top:3px;transform:translateX(-50%);min-width:18px;height:18px;padding:0 4px;border:1.5px solid var(--ink);border-radius:9px;background:var(--panel);color:var(--ink);font-size:.72rem;font-weight:600;line-height:15px;text-align:center;text-decoration:none;white-space:nowrap}
.pmark.still{position:static;transform:none;display:inline-block}
.pmark.many{border-style:double;border-width:3px;line-height:12px}
.axis .track{height:1.7rem;border-top:1px solid var(--rule2)}
.tick{position:absolute;top:.3rem;transform:translateX(-50%);color:var(--ink2);font-size:.78rem;font-variant-numeric:tabular-nums;white-space:nowrap}
.tick.start{transform:none}
.tick.end{transform:translateX(-100%)}
.tip{position:fixed;z-index:10;left:0;top:0;max-width:26rem;padding:.5rem .65rem;border-radius:4px;background:var(--ink);color:var(--page);font-size:.85rem;line-height:1.35;pointer-events:none}
.tip[hidden]{display:none}
.tip b,.tip span{display:block;overflow-wrap:anywhere}
.tip span{opacity:.86}

.turn{margin-top:1.3rem}
.turnhead{padding:.65rem .9rem .7rem;border:1px solid var(--rule);border-radius:6px;background:var(--panel)}
.turnhead h3{display:flex;flex-wrap:wrap;align-items:baseline;gap:.2rem .9rem}
.turnhead .when,.turnhead .took{font-family:var(--sans);font-weight:400}
.turnhead .prose,.turnhead .clip{margin-top:.3rem}
.turnhead p{margin:.3rem 0 0}
.turn>.quiet{margin:.6rem 0 0 .9rem}
.steps{list-style:none;margin:0;padding:0}
.step{padding:.55rem 0 .55rem .9rem;border-left:3px solid var(--main);border-bottom:1px solid var(--rule)}
.agent .step{border-left-color:var(--sub)}
.line{display:grid;grid-template-columns:4.3rem 3.6rem 7rem minmax(0,1fr) max-content max-content;column-gap:.75rem;align-items:baseline}
.when,.sid,.took{color:var(--ink2);font-size:.85rem;font-variant-numeric:tabular-nums;white-space:nowrap}
.took{text-align:right}
.tool{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.what{overflow-wrap:anywhere}
.mark{display:inline-flex;align-items:center;gap:.25rem;color:var(--ink2);font-size:.8rem;font-weight:600;white-space:nowrap}
.mark.bad{color:var(--bad-ink)}
.notes,.boxes{margin-left:9.4rem}
.noterow{display:grid;grid-template-columns:2.4rem minmax(0,1fr);column-gap:.6rem;align-items:baseline;margin-top:.15rem}
.nk{color:var(--ink2);font-size:.85rem}
.nv{overflow-wrap:anywhere}
.boxes{display:flex;flex-wrap:wrap;gap:.1rem 1.3rem;margin-top:.25rem}
.box{min-width:0}
.box[open]{flex-basis:100%}
.box>summary{width:fit-content;color:var(--ink2);font-size:.85rem}
.fk{margin-top:.45rem;color:var(--ink2);font-size:.8rem}
pre{margin:.3rem 0 .2rem;padding:.6rem .75rem;max-height:26rem;overflow:auto;border-radius:4px;background:var(--code);font:12.5px/1.45 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.event{display:grid;grid-template-columns:4.3rem max-content minmax(0,1fr);column-gap:.75rem;align-items:baseline;padding:.45rem 0 .45rem .9rem;border-left:3px solid var(--rule2);border-bottom:1px solid var(--rule)}
.ek{display:inline-flex;align-items:center;gap:.3rem;font-weight:600}
.event.bad .ek{color:var(--bad-ink)}
.ev{overflow-wrap:anywhere}
.agent{margin:.6rem 0 0 1.2rem;border:1px solid var(--rule);border-radius:6px;background:var(--panel)}
.agent>summary{display:flex;flex-wrap:wrap;align-items:baseline;gap:.2rem .8rem;padding:.5rem .8rem}
.agent>summary::before{content:"";align-self:center;border:5px solid transparent;border-left:7px solid var(--ink2);border-right:0}
.agent[open]>summary::before{border:5px solid transparent;border-top:7px solid var(--ink2);border-bottom:0}
.agent>summary::-webkit-details-marker{display:none}
.adesc{font-weight:500}
.fact{color:var(--ink2);font-size:.85rem;font-variant-numeric:tabular-nums}
.inner{padding:0 .8rem .7rem}
.said{margin:.2rem 0 .6rem}
.turn>.agent{margin-left:0}
.step:target>.line,.event:target,.agent:target>summary,.turn:target>.turnhead{background:var(--mark)}

.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.9rem}
th,td{padding:.45rem .7rem;border-bottom:1px solid var(--rule);text-align:right;vertical-align:top;white-space:nowrap;font-variant-numeric:tabular-nums}
thead th{border-bottom-color:var(--rule2);color:var(--ink2);font-weight:600}
th:first-child{padding-left:0;text-align:left}
tbody th{font-weight:500}
tr.total th,tr.total td{border-top:1px solid var(--rule2);border-bottom:0;font-weight:700}
.sub2{display:block;color:var(--ink2);font-size:.8rem;font-weight:400}
.method{margin:1rem 0 0;padding-left:1.1rem;max-width:48rem;color:var(--ink2);font-size:.9rem}
.method li{margin:.3rem 0}
.flagged{color:var(--ink)}
.flagged .ico{margin-right:.35rem;color:var(--warn-ink)}
#telemetry h3{margin-top:1.6rem}

.foot{margin-top:2.6rem;padding-top:1rem;padding-bottom:3rem;border-top:1px solid var(--rule2);color:var(--ink2);font-size:.85rem}
.foot .facts{margin:0;padding:0;border:0}
.foot .facts dt{color:var(--ink2)}
.foot p{margin:.8rem 0 0;max-width:48rem}
.foot ul{margin:.3rem 0 0;padding-left:1.1rem}
.foot h3{margin-top:1rem;font-size:.95rem}

@media (max-width:860px){
.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}
.tile,.tile:first-child{padding:.8rem .8rem .8rem 0}
.tile+.tile{border-left:0}
.tile:nth-child(n+3){border-top:1px solid var(--rule)}
:root{--who:7.5rem}
.line{grid-template-columns:max-content max-content minmax(0,1fr) max-content max-content}
.line .what{grid-column:1/-1;grid-row:2}
.notes,.boxes{margin-left:0}
.agent{margin-left:.3rem}
}
@media print{
.band{background:none;color:var(--ink);border-bottom:2px solid var(--ink)}
.kicker,.band .facts dt{color:var(--ink2)}
.tip,.skip{display:none}
pre{max-height:none}
}
"""
)

_JS = """
(function () {
  var holder = document.getElementById('debrief-data');
  var steps = {};
  try { steps = JSON.parse(holder.textContent).steps || {}; } catch (e) { return; }
  var tip = document.getElementById('tip');
  var bars = Array.prototype.slice.call(document.querySelectorAll('.bar'));
  var hot = null;

  function add(tag, text) {
    if (!text) { return; }
    var el = document.createElement(tag);
    el.textContent = text;
    tip.appendChild(el);
  }
  function show(bar) {
    var id = bar.getAttribute('data-step');
    var s = steps[id];
    if (!s) { return; }
    if (hot && hot !== bar) { hot.classList.remove('hot'); }
    hot = bar;
    bar.classList.add('hot');
    tip.textContent = '';
    add('b', id + '  ' + s.tool);
    add('span', s.what);
    add('span', s.why ? 'Why: ' + s.why : '');
    add('span', s.got ? 'Got: ' + s.got : '');
    add('span', [s.who, s.at ? 'at ' + s.at : '', s.took ? 'took ' + s.took : ''].filter(Boolean).join(', '));
    tip.hidden = false;
    var r = bar.getBoundingClientRect();
    var t = tip.getBoundingClientRect();
    var x = Math.min(Math.max(8, r.left + r.width / 2 - t.width / 2), window.innerWidth - t.width - 8);
    var y = r.top - t.height - 10;
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = (y < 8 ? r.bottom + 10 : y) + 'px';
  }
  function hide() {
    if (hot) { hot.classList.remove('hot'); }
    hot = null;
    tip.hidden = true;
  }
  // The pointer only has to come near a bar: thin bars get a target far bigger than themselves.
  function nearest(track, x, y) {
    var best = null;
    var reach = 13;
    var list = track.querySelectorAll('.bar');
    for (var i = 0; i < list.length; i++) {
      var r = list[i].getBoundingClientRect();
      var dx = x < r.left ? r.left - x : x > r.right ? x - r.right : 0;
      var dy = y < r.top ? r.top - y : y > r.bottom ? y - r.bottom : 0;
      var d = Math.sqrt(dx * dx + dy * dy);
      if (d < reach) { reach = d; best = list[i]; }
    }
    return best;
  }
  Array.prototype.forEach.call(document.querySelectorAll('.lane .track'), function (track) {
    track.addEventListener('mousemove', function (e) {
      var bar = nearest(track, e.clientX, e.clientY);
      if (bar) { show(bar); } else { hide(); }
    });
    track.addEventListener('mouseleave', hide);
    track.addEventListener('click', function (e) {
      if (e.target.closest && e.target.closest('.bar')) { return; }
      var bar = nearest(track, e.clientX, e.clientY);
      if (bar) { location.hash = bar.getAttribute('href'); }
    });
  });
  // One stop for the Tab key; the arrow keys move from bar to bar.
  bars.forEach(function (bar, i) {
    bar.tabIndex = i === 0 ? 0 : -1;
    bar.addEventListener('focus', function () { show(bar); });
    bar.addEventListener('blur', hide);
    bar.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') { hide(); return; }
      var j = e.key === 'ArrowRight' ? i + 1 : e.key === 'ArrowLeft' ? i - 1
        : e.key === 'Home' ? 0 : e.key === 'End' ? bars.length - 1 : -1;
      if (j < 0 || j >= bars.length) { return; }
      e.preventDefault();
      bar.tabIndex = -1;
      bars[j].tabIndex = 0;
      bars[j].focus();
    });
  });
  // A link to a step inside a closed sub-agent opens what hides it.
  function reveal() {
    var id = '';
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (e) { return; }
    var el = id ? document.getElementById(id) : null;
    if (!el) { return; }
    for (var p = el.parentElement; p; p = p.parentElement) {
      if (p.tagName === 'DETAILS') { p.open = true; }
    }
    el.scrollIntoView({ block: 'center' });
  }
  window.addEventListener('hashchange', reveal);
  reveal();
})();
"""
