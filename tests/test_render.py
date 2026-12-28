import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

from debrief import __version__, baseline
from debrief.analyze import scope_stats, timeline
from debrief.cost import load_prices
from debrief.flags import Verdict, collect
from debrief.model import Actor, ApiCall, Step, Trace, Turn, Usage, parse_ts
from debrief.render import duration_text, money_text, offset_text, render_report, size_text

TABLE = load_prices(Path(__file__).parent / "fixtures" / "prices.json")
T0 = parse_ts("2026-12-24T10:00:00Z")
SESSION_ID = "11111111-2222-3333-4444-555555555555"
HOSTILE = "<img src=x onerror=alert(1)>"
BREAKOUT = 'x" onmouseover="alert(2)'
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
LINK_ATTRS = ("src", "href", "xlink:href", "action", "formaction", "data", "poster", "srcset", "background", "ping")


class Doc(HTMLParser):
    """The report as a browser would see it: every element with its attributes, ancestors and text."""

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.elements = []
        self._open = []
        self.feed(html)
        self.close()

    def _element(self, tag, attrs):
        el = {"tag": tag, "attrs": dict(attrs), "ancestors": list(self._open), "parts": []}
        self.elements.append(el)
        return el

    def handle_starttag(self, tag, attrs):
        el = self._element(tag, attrs)
        if tag not in VOID:
            self._open.append(el)

    def handle_startendtag(self, tag, attrs):
        self._element(tag, attrs)

    def handle_endtag(self, tag):
        for i in range(len(self._open) - 1, -1, -1):
            if self._open[i]["tag"] == tag:
                del self._open[i:]
                return

    def handle_data(self, data):
        for el in self._open:
            el["parts"].append(data)

    @staticmethod
    def text(el):
        return "".join(el["parts"])

    @staticmethod
    def classes(el):
        return (el["attrs"].get("class") or "").split()

    def find(self, tag=None, cls=None, inside=None):
        return [el for el in self.elements
                if (tag is None or el["tag"] == tag)
                and (cls is None or cls in self.classes(el))
                and (inside is None or any(a is inside for a in el["ancestors"]))]

    def by_id(self, id):
        found = [el for el in self.elements if el["attrs"].get("id") == id]
        if len(found) != 1:
            raise AssertionError("expected one element with id %r, found %d" % (id, len(found)))
        return found[0]

    def section(self, id):
        return self.text(self.by_id(id))


def step(id, started, ended, actor="main", tool="Bash", input=None, **kw):
    return Step(id=id, tool_use_id="toolu_" + id, actor=actor, tool=tool, input=input or {},
                started=None if started is None else T0 + started,
                ended=None if ended is None else T0 + ended, **kw)


def call(id, at, model="m-test", **usage):
    return ApiCall(id=id, model=model, ts=T0 + at, usage=Usage(**usage))


def sample_trace():
    """A headless run: three main-thread calls, one of which hands off to a sub-agent that makes two."""
    main = Actor(
        key="main", kind="main", name="main", started=T0, ended=T0 + 206, models=["m-test"],
        steps=[
            step("m01", 2, 5, input={"command": "ls -la /work/proj", "description": "List the project files"},
                 recorded_purpose="List the project files", result_text="total 12\nREADME.md\nsrc", result_bytes=22),
            step("m02", 10, 180, tool="Agent", child_actor="a1",
                 input={"subagent_type": "kit:findings-browser", "description": "List reachable findings",
                        "prompt": "List the reachable critical findings."},
                 recorded_purpose="List reachable findings", result_text="Found 3 findings.", result_bytes=17),
            step("m03", 190, 191, tool="Read", input={"file_path": "/work/proj/README.md"},
                 said_before="Now let me check the README.", result_text="1\t# Project\n2\tHello", result_bytes=20),
        ],
        calls=[call("c1", 1, input=1000, output=500), call("c2", 200, output=100)])
    sub = Actor(
        key="a1", kind="subagent", name="kit:findings-browser", description="List reachable findings",
        prompt="List the reachable critical findings.", parent="main", parent_step="m02", agent_id="abc123",
        models=["m-test"], started=T0 + 10.5, ended=T0 + 179, finished=True,
        steps=[
            step("a1.01", 12, 14, actor="a1", tool="Grep", input={"pattern": "CVE-", "path": "src"},
                 result_text="src/a.py:3: CVE-2026-0001", result_bytes=25),
            step("a1.02", 20, 21, actor="a1", input={"command": "false"}, is_error=True,
                 result_text="Exit code 1", result_bytes=11),
        ],
        calls=[call("c3", 11, output=300, cache_read=10000)], final_text="Found 3 findings.")
    return Trace(
        harness="claude", session_id=SESSION_ID, title="List reachable findings", cwd="/work/proj",
        git_branch="main", version="2.1.358", entrypoint="sdk-cli", started=T0, ended=T0 + 206,
        turns=[Turn(0, "use the findings-browser agent to list reachable findings", "prompt", T0, duration_ms=206000)],
        actors={"main": main, "a1": sub}, final_answer="There are 3 reachable findings.",
        source_path="/home/u/.claude/projects/p/%s.jsonl" % SESSION_ID)


def two_prompt_trace():
    """An interactive session: the sample run, then a second prompt an hour later."""
    trace = sample_trace()
    main = trace.actors["main"]
    main.steps.append(step("m04", 3806, 3809, turn=1, input={"command": "echo done"}, result_text="done", result_bytes=4))
    main.calls.append(call("c4", 3810, output=10))
    main.ended = trace.ended = T0 + 3812
    trace.turns.append(Turn(1, "now summarise what you found", "prompt", T0 + 3800))
    trace.entrypoint = "cli"
    return trace


def page(trace=None, verdict=None, redactions=0, prices=TABLE):
    trace = trace if trace is not None else sample_trace()
    baseline.apply(trace)
    return render_report(trace, scope_stats(trace, prices), timeline(trace), collect(trace),
                         verdict or Verdict("WARN", "one tool call failed"), prices, redactions)


def doc(*args, **kw):
    return Doc(page(*args, **kw))


def percent(el, name):
    found = re.search(r"(?:^|;)\s*%s:\s*([0-9.]+)%%" % name, el["attrs"].get("style", ""))
    if not found:
        raise AssertionError("no %s in style %r" % (name, el["attrs"].get("style")))
    return float(found.group(1))


def data_block(html):
    found = re.search(r'<script type="application/json" id="debrief-data">(.*?)</script>', html, re.S)
    return json.loads(found.group(1))


class FormatTest(unittest.TestCase):
    def test_durations(self):
        self.assertEqual([duration_text(s) for s in (0.4, 3.0, 9.96, 45, 59.6, 206, 3600, 5400)],
                         ["0.4s", "3.0s", "10s", "45s", "1m 00s", "3m 26s", "1h 00m", "1h 30m"])
        self.assertEqual(duration_text(None), "–")

    def test_offsets_from_the_start(self):
        self.assertEqual([offset_text(s) for s in (0, 2.9, 206, 3723)], ["+0:00", "+0:02", "+3:26", "+1:02:03"])
        self.assertEqual(offset_text(None), "")

    def test_sizes(self):
        self.assertEqual([size_text(n) for n in (0, 22, 1536, 5_000_000)], ["0 B", "22 B", "1.5 KB", "4.8 MB"])

    def test_money_keeps_enough_digits_to_compare_small_runs(self):
        self.assertEqual([money_text(x) for x in (0, 0.0042, 0.013, 0.9748, 8.3491, 123.456)],
                         ["$0.00", "$0.0042", "$0.013", "$0.975", "$8.35", "$123.46"])
        self.assertEqual([money_text(x) for x in (0.008, 0.5, 0.0135, 0.9996, 0.0000123)],
                         ["$0.008", "$0.50", "$0.0135", "$1.00", "$0.0000123"], "three significant digits under a dollar")
        self.assertEqual(money_text(None), "n/a")


class DocumentTest(unittest.TestCase):
    def test_is_one_complete_html_document(self):
        html = page()
        self.assertTrue(html.startswith("<!DOCTYPE html>\n<html lang=\"en\">"))
        self.assertTrue(html.rstrip().endswith("</html>"))
        d = Doc(html)
        self.assertEqual(len(d.find("html")), 1)
        self.assertEqual(d.find("meta")[0]["attrs"].get("charset"), "utf-8")
        self.assertTrue(any(m["attrs"].get("name") == "viewport" for m in d.find("meta")))
        self.assertIn("List reachable findings", d.text(d.find("title")[0]))

    def test_has_every_section(self):
        html = page()
        for heading in ("What happened", "Evidence", "Final answer", "Timeline", "Steps", "Telemetry"):
            self.assertIn(heading, html)
        d = Doc(html)
        self.assertEqual([d.text(h).strip() for h in d.find("h2")],
                         ["At a glance", "What happened", "Evidence", "Final answer", "Timeline", "Steps", "Telemetry"])
        self.assertEqual(len(d.find("h1")), 1)
        self.assertEqual(len(d.find("footer")), 1)

    def test_ids_are_unique(self):
        ids = [el["attrs"]["id"] for el in doc().elements if "id" in el["attrs"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_an_empty_trace_still_gives_a_page(self):
        d = Doc(render_report(Trace(harness="claude", session_id=""), [], timeline(Trace(harness="claude", session_id="")),
                              collect(Trace(harness="claude", session_id="")), Verdict("FAIL", "nothing recorded"), TABLE))
        self.assertEqual(len(d.find("h2")), 7)
        self.assertIn("No tool calls were recorded", d.section("steps"))
        self.assertIn("Nothing to draw", d.section("timeline"))

    def test_the_same_trace_gives_the_same_page(self):
        self.assertEqual(page(), page())


class MastheadTest(unittest.TestCase):
    def test_masthead_names_the_session(self):
        d = doc()
        head = d.text(d.find("header")[0])
        self.assertEqual(d.text(d.find("h1")[0]).strip(), "List reachable findings")
        for expected in ("headless", "Claude Code", "55555", "3m 26s", "m-test"):
            self.assertIn(expected, head)
        self.assertNotIn("interactive", head)
        stamps = [t["attrs"].get("datetime") for t in d.find("time")]
        self.assertIn("2026-12-24T10:00:00Z", stamps)
        self.assertIn("2026-12-24T10:03:26Z", stamps)

    def test_a_terminal_session_is_called_interactive(self):
        trace = sample_trace()
        trace.entrypoint = "cli"
        d = doc(trace)
        self.assertIn("interactive", d.text(d.find("header")[0]))

    def test_a_session_without_a_title_is_still_named(self):
        trace = sample_trace()
        trace.title = ""
        self.assertEqual(Doc.text(doc(trace).find("h1")[0]).strip(), "Untitled session")

    def test_a_session_run_as_an_agent_names_the_agent(self):
        trace = sample_trace()
        trace.main_agent = "kit:continuous-pentesting"
        d = doc(trace)
        self.assertIn("continuous-pentesting", d.text(d.find("header")[0]))

    def test_verdict_shows_level_and_reason_in_words(self):
        for level, word in (("PASS", "Pass"), ("WARN", "Warn"), ("FAIL", "Fail")):
            d = doc(verdict=Verdict(level, "because of %s" % level))
            pill = d.find(cls="verdict")
            self.assertEqual(len(pill), 1)
            self.assertIn(level.lower(), d.classes(pill[0]))
            self.assertIn(word, d.text(pill[0]))
            self.assertIn("because of %s" % level, d.text(pill[0]))
            self.assertEqual(len(d.find("svg", inside=pill[0])), 1, "the level is never shown by colour alone")


class TilesTest(unittest.TestCase):
    def tiles(self, trace=None, **kw):
        d = doc(trace, **kw)
        return [d.text(t) for t in d.find(cls="tile")]

    def test_tiles_show_time_tokens_cost_calls_and_agents(self):
        tiles = self.tiles()
        self.assertEqual(len(tiles), 5)
        for tile, label, figure in zip(tiles, ("Wall time", "Tokens", "Cost", "Tool calls", "Sub-agents"),
                                       ("3m 26s", "1,900", "$0.013", "5", "1")):
            self.assertIn(label, tile)
            self.assertIn(figure, tile)
        self.assertIn("10,000", tiles[1], "cache reads are shown beside the token count")
        self.assertIn("estimated", tiles[2])
        self.assertIn("1 failed", tiles[3])
        self.assertIn("findings-browser", tiles[4])

    def test_unknown_cost_shows_na(self):
        trace = sample_trace()
        trace.actors["a1"].calls[0].model = "mystery-1"
        html = page(trace)
        self.assertIn("n/a", html)
        d = Doc(html)
        self.assertIn("n/a", d.text(d.find(cls="tile")[2]))
        self.assertIn("mystery-1", d.section("telemetry"))

    def test_recorded_cost_leads_and_the_estimate_sits_beside_it(self):
        trace = sample_trace()
        trace.harness_cost = {"total_usd": 0.0142, "unknown_model_cost": False, "api_ms": None, "tool_ms": None, "models": {}}
        d = doc(trace)
        tile = " ".join(d.text(d.find(cls="tile")[2]).split())
        self.assertLess(tile.index("$0.0142"), tile.index("$0.013"), "the recorded total is the headline figure")
        self.assertIn("recorded", tile)
        self.assertIn("estimated", tile)
        self.assertNotIn("differ", d.section("telemetry"))
        self.assertIn("$0.0142", d.section("telemetry"))

    def test_recorded_and_estimated_cost_far_apart_is_called_out(self):
        trace = sample_trace()
        trace.harness_cost = {"total_usd": 0.02, "unknown_model_cost": False, "api_ms": None, "tool_ms": None, "models": {}}
        d = doc(trace)
        self.assertIn("$0.02", d.text(d.find(cls="tile")[2]))
        note = d.section("telemetry")
        self.assertIn("differ", note)
        self.assertIn("35%", note)
        self.assertIn("does not write to the transcript", note)
        self.assertIn("The recorded total is the higher one", note)

    def test_an_estimate_above_the_recorded_total_points_at_a_stale_total(self):
        trace = sample_trace()
        trace.harness_cost = {"total_usd": 0.0085, "unknown_model_cost": False, "api_ms": None, "tool_ms": None, "models": {}}
        note = " ".join(doc(trace).section("telemetry").split())
        self.assertIn("differ by 53%", note)
        self.assertIn("The estimate is the higher one", note)
        self.assertIn("still running", note)

    def test_time_spent_waiting_for_a_person_is_shown_apart(self):
        tile = self.tiles(two_prompt_trace())[0]
        self.assertIn("1h 03m", tile)
        self.assertIn("3m 32s", tile)
        self.assertIn("active", tile)


class StoryTest(unittest.TestCase):
    def test_unnarrated_notice(self):
        html = page()
        self.assertIn("not narrated", html)
        self.assertIn("not narrated", Doc(html).section("what-happened"))

    def test_the_story_is_shown_when_the_session_narrated_itself(self):
        trace = sample_trace()
        trace.narration = {"v": 1, "story": "The main session handed the search to findings-browser.\n\nIt found three.",
                           "outcome": {"status": "completed", "why": "all findings were listed"}}
        d = doc(trace)
        story = d.section("what-happened")
        self.assertIn("The main session handed the search to findings-browser.", story)
        self.assertIn("It found three.", story)
        self.assertNotIn("not narrated", story)
        evidence = d.section("evidence")
        self.assertIn("completed", evidence)
        self.assertIn("all findings were listed", evidence)
        self.assertIn("reported", evidence)


class EvidenceTest(unittest.TestCase):
    def chips(self, trace=None):
        d = doc(trace)
        return d, d.find(cls="chip", inside=d.by_id("evidence"))

    def test_evidence_has_a_chip_per_signal(self):
        d, chips = self.chips()
        self.assertEqual([" ".join(d.text(c).split()) for c in chips], [
            "Ended normally", "No failed model requests", "1 tool error a1.02", "No permission denials",
            "No write calls detected",
            "Expected agent findings-browser was invoked", "No repeated calls", "No compactions",
            "No unfinished sub-agents"])

    def test_chips_say_whether_they_need_a_look_with_an_icon_too(self):
        d, chips = self.chips()
        states = ["flag" if "flag" in d.classes(c) else "ok" if "ok" in d.classes(c) else "?" for c in chips]
        self.assertEqual(states, ["ok", "ok", "flag", "ok", "ok", "ok", "ok", "ok", "ok"])
        for chip in chips:
            self.assertEqual(len(d.find("svg", inside=chip)), 1)

    def test_a_flagged_chip_links_to_the_steps_behind_it(self):
        d, chips = self.chips()
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", inside=chips[2])], ["#s-a1.02"])

    def test_every_signal_has_its_flagged_wording(self):
        trace = two_prompt_trace()
        main = trace.actors["main"]
        main.steps[0].permission, main.steps[0].permission_reason, main.steps[0].is_error = "reject", "classifier", True
        main.steps[2].tool, main.steps[2].input = "Write", {"file_path": "/work/proj/out.txt", "content": "x"}
        for n in range(3):
            main.steps.append(step("m%02d" % (5 + n), 3809, 3810, turn=1, input={"command": "date"}, result_text="now"))
        main.steps.append(step("m08", 3811, None, turn=1, input={"command": "sleep 99"}))
        trace.turns[0].prompt = "use the troubleshooting agent to look into it"
        trace.compactions = [{"ts": T0 + 100, "trigger": "auto", "pre_tokens": 167000, "post_tokens": 12000}]
        trace.api_errors = [{"ts": T0 + 150, "actor": "main", "error": "server_error", "text": "API Error: Connection lost"}]
        trace.actors["a1"].finished = False
        d, chips = self.chips(trace)
        self.assertEqual([" ".join(d.text(c).split()) for c in chips], [
            "Did not end normally: it stopped with a tool call still running", "1 failed model request +2:30",
            "2 tool errors m01 a1.02", "1 permission denial m01", "1 write call m03",
            "Expected agent troubleshooting was not invoked",
            "1 call made 3 or more times m05", "1 compaction +1:40", "1 sub-agent did not finish a1"])
        links = [[a["attrs"]["href"] for a in d.find("a", inside=c)] for c in chips]
        self.assertEqual(links, [[], ["#e-2"], ["#s-m01", "#s-a1.02"], ["#s-m01"], ["#s-m03"], [], ["#s-m05"],
                                 ["#e-1"], ["#a-a1"]])
        self.assertTrue(all("flag" in d.classes(c) for c in chips))

    def test_a_chip_links_to_five_and_counts_the_rest(self):
        trace = sample_trace()
        for n in range(7):
            trace.actors["main"].steps.append(step(
                "m%02d" % (10 + n), 192 + n, 192.5 + n, tool="Write",
                input={"file_path": "/work/proj/f%d" % n, "content": "x"}, result_text="File created successfully"))
        d, chips = self.chips(trace)
        self.assertEqual(" ".join(d.text(chips[4]).split()), "7 write calls m10 m11 m12 m13 m14 and 2 more")

    def test_a_repeat_is_found_whatever_the_model_called_it_each_time(self):
        trace = sample_trace()
        for n in range(3):
            trace.actors["main"].steps.append(step(
                "m%02d" % (10 + n), 192 + n, 192.5 + n, result_text="ok",
                input={"command": "npm test", "description": "Run the tests, attempt %d" % (n + 1)}))
        d, chips = self.chips(trace)
        self.assertEqual(" ".join(d.text(chips[6]).split()), "1 call made 3 or more times m10")
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", inside=chips[6])], ["#s-m10"])

    def test_no_expected_agent_is_said_plainly(self):
        trace = sample_trace()
        trace.turns[0].prompt = "list the reachable findings"
        d, chips = self.chips(trace)
        self.assertEqual(d.text(chips[5]).strip(), "No particular agent expected")
        self.assertIn("ok", d.classes(chips[5]))


class FinalAnswerTest(unittest.TestCase):
    def test_a_short_answer_is_shown_whole(self):
        d = doc()
        section = d.by_id("final-answer")
        self.assertIn("There are 3 reachable findings.", d.text(section))
        self.assertEqual(d.find("details", inside=section), [])

    LONG_ANSWER = ("**Verdict: pass.** I checked 20 of the 36 findings and wrote a plan for each.\n\n"
                   "## Read before running\n\n" + "Plans need a login first. " * 40 + "\n\n"
                   "## Counts\n\n" + "- selected: 20\n" * 30 + "\nThe last line of the answer.")

    def test_a_long_answer_shows_how_it_opens_and_keeps_the_rest_behind_a_button(self):
        trace = sample_trace()
        trace.final_answer = self.LONG_ANSWER
        d = doc(trace)
        section = d.by_id("final-answer")
        tldr = d.find(cls="tldr", inside=section)
        self.assertEqual(len(tldr), 1)
        shown = d.text(tldr[0])
        self.assertIn("Verdict: pass. I checked 20 of the 36 findings", shown)
        self.assertNotIn("Plans need a login first.", shown)
        self.assertLessEqual(len(shown), 360)
        more = d.find("details", inside=section)
        self.assertEqual(len(more), 1)
        self.assertEqual(more[0]["attrs"].get("open"), None)
        self.assertNotIn(more[0], tldr[0]["ancestors"])
        full = d.text(more[0])
        for part in ("Verdict: pass.", "Plans need a login first.", "selected: 20", "The last line of the answer."):
            self.assertIn(part, full)
        summary = d.find("summary", inside=more[0])[0]
        self.assertIn("button", d.classes(summary))
        self.assertIn("Show the full answer", d.text(summary))
        self.assertIn("{:,} characters".format(len(self.LONG_ANSWER)), d.text(summary))
        self.assertIn("Hide the full answer", d.text(summary))

    def test_a_long_answer_names_the_sections_the_opening_leaves_out(self):
        trace = sample_trace()
        trace.final_answer = self.LONG_ANSWER
        d = doc(trace)
        covers = d.find(cls="covers", inside=d.by_id("final-answer"))
        self.assertEqual(len(covers), 1)
        self.assertEqual(" ".join(d.text(covers[0]).split()),
                         "The answer opens this way and goes on to cover: Read before running, Counts.")

    def test_many_sections_are_named_up_to_a_point(self):
        trace = sample_trace()
        trace.final_answer = "Opening line.\n\n" + "".join("## Part %d\n\n%s\n\n" % (n, "text " * 100) for n in range(1, 10))
        text = " ".join(doc(trace).section("final-answer").split())
        self.assertIn("goes on to cover: Part 1, Part 2, Part 3, Part 4, Part 5, Part 6 and 3 more sections.", text)

    def test_a_long_answer_without_sections_says_how_long_it_runs(self):
        trace = sample_trace()
        trace.final_answer = "\n".join("Line %d of the answer says something." % n for n in range(1, 41))
        d = doc(trace)
        covers = d.find(cls="covers", inside=d.by_id("final-answer"))
        self.assertEqual(" ".join(d.text(covers[0]).split()), "The answer opens this way and runs to 40 lines.")

    def test_markdown_in_the_answer_is_rendered_not_shown_raw(self):
        trace = sample_trace()
        trace.final_answer = "**Verdict:** `NOT_ATTEMPTED`\n\n- one\n- two"
        d = doc(trace)
        section = d.by_id("final-answer")
        self.assertNotIn("**", d.text(section))
        self.assertNotIn("`", d.text(section))
        self.assertEqual([d.text(e) for e in d.find("strong", inside=section)], ["Verdict:"])
        self.assertEqual([d.text(e) for e in d.find("code", inside=section)], ["NOT_ATTEMPTED"])
        self.assertEqual([d.text(e) for e in d.find("li", inside=section)], ["one", "two"])
        self.assertEqual(d.find("details", inside=section), [])

    def test_an_answer_cut_off_by_a_failed_request_says_so(self):
        trace = sample_trace()
        trace.api_errors = [{"ts": T0 + 204, "actor": "main", "error": "authentication_failed",
                             "text": "Not logged in · Please run /login"}]
        d = doc(trace)
        section = d.by_id("final-answer")
        text = " ".join(d.text(section).split())
        self.assertIn("last model request failed", text)
        self.assertIn("Not logged in · Please run /login", text)
        self.assertIn("There are 3 reachable findings.", text)
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", inside=section)], ["#e-1"])

    def test_text_written_before_the_session_was_cut_short_is_not_passed_off_as_its_answer(self):
        trace = sample_trace()
        trace.actors["main"].calls[-1].stop_reason = "tool_use"
        d = doc(trace)
        section = d.by_id("final-answer")
        text = " ".join(d.text(section).split())
        self.assertIn("The session did not end normally: it stopped after a tool result, before the model went on.",
                      text)
        self.assertIn("may not be its answer", text)
        self.assertIn("There are 3 reachable findings.", text)
        self.assertEqual(len(d.find(cls="flagged", inside=section)), 1)
        chips = d.find(cls="chip", inside=d.by_id("evidence"))
        self.assertEqual(" ".join(d.text(chips[0]).split()),
                         "Did not end normally: it stopped after a tool result, before the model went on")

    def test_a_normal_end_carries_no_such_warning(self):
        d = doc()
        self.assertEqual(d.find(cls="flagged", inside=d.by_id("final-answer")), [])

    def test_a_failed_request_the_session_got_past_is_not_raised_with_the_answer(self):
        trace = sample_trace()
        trace.api_errors = [{"ts": T0 + 100, "actor": "main", "error": "server_error", "text": "API Error: Connection lost"}]
        self.assertNotIn("request failed", doc(trace).section("final-answer"))

    def test_no_final_answer_is_said_plainly(self):
        trace = sample_trace()
        trace.final_answer = ""
        self.assertIn("No final answer was recorded", doc(trace).section("final-answer"))


class TimelineTest(unittest.TestCase):
    def test_timeline_has_a_lane_per_actor_and_a_linked_bar_per_finished_step(self):
        d = doc()
        tape = d.by_id("timeline")
        lanes = d.find(cls="lane", inside=tape)
        self.assertEqual(len(lanes), 2)
        self.assertIn("Main session", d.text(lanes[0]))
        self.assertIn("findings-browser", d.text(lanes[1]))
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", cls="bar", inside=lanes[0])],
                         ["#s-m01", "#s-m02", "#s-m03"])
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", cls="bar", inside=lanes[1])],
                         ["#s-a1.01", "#s-a1.02"])

    def test_bars_sit_where_their_steps_happened(self):
        d = doc()
        bars = {a["attrs"]["data-step"]: a for a in d.find("a", cls="bar")}
        self.assertAlmostEqual(percent(bars["m01"], "left"), 2 / 206 * 100, places=1)
        self.assertAlmostEqual(percent(bars["m01"], "width"), 3 / 206 * 100, places=1)
        self.assertAlmostEqual(percent(bars["m02"], "left") + percent(bars["m02"], "width"), 180 / 206 * 100, places=1)
        self.assertLess(percent(bars["a1.01"], "left"), percent(bars["a1.02"], "left"))

    def test_bars_say_what_they_are_to_a_screen_reader(self):
        d = doc()
        label = d.find("a", cls="bar")[0]["attrs"]["aria-label"]
        for part in ("m01", "Bash", "ls -la /work/proj", "+0:02", "3.0s"):
            self.assertIn(part, label)

    def test_errors_are_marked_by_shape_as_well_as_colour(self):
        d = doc()
        bars = {a["attrs"]["data-step"]: a for a in d.find("a", cls="bar")}
        self.assertIn("err", d.classes(bars["a1.02"]))
        self.assertEqual(len(d.find(cls="errmark", inside=bars["a1.02"])), 1)
        self.assertNotIn("err", d.classes(bars["a1.01"]))
        self.assertEqual(d.find(cls="errmark", inside=bars["a1.01"]), [])
        legend = d.text(d.find(cls="legend", inside=d.by_id("timeline"))[0])
        for entry in ("Main session", "Sub-agent", "Error"):
            self.assertIn(entry, legend)

    def test_overlapping_calls_get_rows_of_their_own(self):
        trace = sample_trace()
        main = trace.actors["main"]
        main.steps[1:1] = [step("m90", 3, 6, input={"command": "a"}), step("m91", 4, 7, input={"command": "b"})]
        d = doc(trace)
        rows = {a["attrs"]["data-step"]: re.search(r"--row:\s*(\d+)", a["attrs"]["style"]).group(1)
                for a in d.find("a", cls="bar")}
        self.assertEqual((rows["m01"], rows["m90"], rows["m91"], rows["m02"]), ("0", "1", "2", "0"))

    def test_a_call_with_no_result_has_no_bar_but_is_still_listed(self):
        trace = sample_trace()
        trace.actors["main"].steps.append(step("m04", 200, None, input={"command": "sleep 99"}))
        d = doc(trace)
        self.assertNotIn("#s-m04", [a["attrs"]["href"] for a in d.find("a", cls="bar")])
        self.assertIn("No result recorded", d.text(d.by_id("s-m04")))

    def test_a_session_without_times_says_there_is_nothing_to_draw(self):
        trace = sample_trace()
        trace.started = trace.ended = None
        for actor in trace.actors.values():
            actor.started = actor.ended = None
            for s in actor.steps:
                s.started = s.ended = None
        d = doc(trace)
        self.assertIn("Nothing to draw", d.section("timeline"))
        self.assertEqual(d.find("a", cls="bar"), [])
        self.assertEqual(len(d.find("li", cls="step")), 5)

    def test_time_spent_waiting_for_a_person_is_folded_away(self):
        d = doc(two_prompt_trace())
        tape = d.by_id("timeline")
        folds = d.find(cls="fold", inside=tape)
        self.assertEqual(len(folds), 1)
        self.assertIn("1h 00m", d.text(folds[0]) + folds[0]["attrs"].get("title", ""))
        bars = {a["attrs"]["data-step"]: a for a in d.find("a", cls="bar")}
        self.assertGreater(percent(bars["m01"], "width"), 1.0, "3 of 212 active seconds, not 3 of 3,812")
        self.assertGreater(percent(bars["m04"], "left"), percent(bars["m03"], "left") + percent(folds[0], "width"))
        self.assertLessEqual(percent(bars["m04"], "left") + percent(bars["m04"], "width"), 100.0)
        self.assertIn("folded", d.text(d.find(cls="legend", inside=tape)[0]))

    def test_a_short_wait_is_drawn_to_scale(self):
        trace = two_prompt_trace()
        for s in trace.actors["main"].steps[3:]:
            s.started, s.ended = s.started - 3590, s.ended - 3590
        trace.actors["main"].calls[-1].ts -= 3590
        trace.turns[1].ts -= 3590
        trace.ended = trace.actors["main"].ended = T0 + 222
        d = doc(trace)
        self.assertEqual(d.find(cls="fold", inside=d.by_id("timeline")), [])

    def test_prompts_are_marked_when_there_is_more_than_one(self):
        d = doc(two_prompt_trace())
        marks = d.find("a", cls="pmark", inside=d.by_id("timeline"))
        self.assertEqual([a["attrs"]["href"] for a in marks], ["#t-0", "#t-1"])
        self.assertEqual(doc().find("a", cls="pmark"), [])

    def test_a_shell_command_turn_is_marked_with_a_dollar_not_an_alert(self):
        trace = two_prompt_trace()
        trace.ended = trace.actors["main"].ended = T0 + 3900
        trace.turns.append(Turn(2, "git status", "bash", T0 + 3830))
        trace.turns.append(Turn(3, "/model opus", "command", T0 + 3860))
        d = doc(trace)
        self.assertEqual([d.text(a).strip() for a in d.find("a", cls="pmark")], ["1", "2", "$", "/"])

    def test_prompts_too_close_to_tell_apart_share_one_mark(self):
        trace = two_prompt_trace()
        trace.ended = trace.actors["main"].ended = T0 + 3900
        trace.turns.append(Turn(2, "and one more thing", "prompt", T0 + 3830))
        trace.turns.append(Turn(3, "sorry, also this", "prompt", T0 + 3830.2))
        trace.turns.append(Turn(4, "git status", "bash", T0 + 3830.4))
        d = doc(trace)
        tape = d.by_id("timeline")
        marks = d.find("a", cls="pmark", inside=tape)
        self.assertEqual([d.text(a).strip() for a in marks], ["1", "2", "3–4"])
        self.assertEqual([a["attrs"]["href"] for a in marks], ["#t-0", "#t-1", "#t-2"])
        self.assertEqual(["many" in d.classes(a) for a in marks], [False, False, True])
        self.assertEqual(marks[2]["attrs"]["aria-label"],
                         "3 turns close together, +1:03:50 to +1:03:50: Prompt 3, Prompt 4, Shell command")
        self.assertEqual(len(d.find(cls="pline", inside=tape)), 5)
        lefts = [percent(a, "left") for a in marks]
        self.assertEqual(lefts, sorted(lefts))
        self.assertGreaterEqual(lefts[2] - lefts[1], 2.3)

    def test_wide_marks_that_would_run_into_each_other_are_joined_too(self):
        trace = two_prompt_trace()
        for index, at in enumerate((3800.3, 3806, 3806.3), start=2):
            trace.turns.append(Turn(index, "more", "prompt", T0 + at))
        d = doc(trace)
        self.assertEqual([d.text(a).strip() for a in d.find("a", cls="pmark")], ["1", "2–5"])

    def test_marks_at_either_end_stay_inside_the_tape(self):
        trace = two_prompt_trace()
        trace.turns.append(Turn(2, "last words", "prompt", T0 + 3812))
        d = doc(trace)
        lefts = [percent(a, "left") for a in d.find("a", cls="pmark")]
        self.assertEqual(len(lefts), 3)
        self.assertGreater(lefts[0], 1.0)
        self.assertLess(lefts[-1], 99.0)

    def test_a_mark_shared_by_one_prompt_and_other_turns_says_there_is_more(self):
        trace = two_prompt_trace()
        trace.turns.append(Turn(2, "git status", "bash", T0 + 3800.5))
        d = doc(trace)
        self.assertEqual([d.text(a).strip() for a in d.find("a", cls="pmark")], ["1", "2+"])

    def test_the_axis_reads_left_to_right_in_session_time(self):
        d = doc()
        ticks = d.find(cls="tick", inside=d.by_id("timeline"))
        self.assertGreaterEqual(len(ticks), 3)
        places = [percent(t, "left") for t in ticks]
        self.assertEqual(places, sorted(places))
        self.assertEqual(d.text(ticks[0]).strip(), "0:00")

    def test_embedded_data_describes_every_bar(self):
        html = page()
        data = data_block(html)
        self.assertEqual(sorted(data["steps"]), ["a1.01", "a1.02", "m01", "m02", "m03"])
        self.assertEqual(data["steps"]["m01"], {
            "tool": "Bash", "what": "ls -la /work/proj", "why": "List the project files",
            "got": "total 12 (+2 more lines)", "at": "+0:02", "took": "3.0s", "who": "Main session"})
        self.assertEqual(data["steps"]["a1.02"]["who"], "a1 findings-browser")
        self.assertEqual(data["steps"]["a1.01"]["why"], "", "a purpose that only restates the call is left out")


class StepsTest(unittest.TestCase):
    def test_steps_are_grouped_by_turn_with_the_prompt_as_header(self):
        d = doc(two_prompt_trace())
        turns = d.find("section", cls="turn")
        self.assertEqual([t["attrs"]["id"] for t in turns], ["t-0", "t-1"])
        heads = [d.text(d.find(cls="turnhead", inside=t)[0]) for t in turns]
        self.assertIn("use the findings-browser agent to list reachable findings", heads[0])
        self.assertIn("Prompt 1", heads[0])
        self.assertIn("now summarise what you found", heads[1])
        self.assertIn("Prompt 2", heads[1])
        self.assertIn("+1:03:20", heads[1])
        own = [[s["attrs"]["id"] for s in d.find("li", cls="step", inside=t)] for t in turns]
        self.assertEqual(own, [["s-m01", "s-m02", "s-a1.01", "s-a1.02", "s-m03"], ["s-m04"]])

    def test_turn_kinds_are_named_for_a_reader(self):
        trace = two_prompt_trace()
        trace.turns[1].kind = "notification"
        trace.turns.append(Turn(2, "/model opus", "command", T0 + 3811))
        trace.turns.append(Turn(3, "git status", "bash", T0 + 3811.5))
        trace.turns.append(Turn(4, "hello from another session", "peer", T0 + 3811.8))
        d = doc(trace)
        heads = [" ".join(d.text(h).split()) for h in d.find(cls="turnhead")]
        self.assertIn("Prompt 1", heads[0])
        self.assertIn("Task notification", heads[1])
        self.assertIn("Command", heads[2])
        self.assertIn("Shell command", heads[3])
        self.assertIn("Message from another session", heads[4])
        self.assertIn("No tool calls in this turn", d.text(d.by_id("t-2")))

    def test_calls_made_before_the_first_prompt_have_their_own_group(self):
        trace = sample_trace()
        trace.actors["main"].steps[0].turn = -1
        d = doc(trace)
        turns = d.find("section", cls="turn")
        self.assertEqual([t["attrs"]["id"] for t in turns], ["t-before", "t-0"])
        self.assertIn("Before the first prompt", d.text(turns[0]))
        self.assertEqual([s["attrs"]["id"] for s in d.find("li", cls="step", inside=turns[0])], ["s-m01"])

    def test_a_long_prompt_is_collapsed(self):
        trace = sample_trace()
        trace.turns[0].prompt = "use the findings-browser agent to list findings. " + "context " * 600
        d = doc(trace)
        head = d.find(cls="turnhead")[0]
        more = d.find("details", inside=head)
        self.assertEqual(len(more), 1)
        self.assertIn(trace.turns[0].prompt.strip(), d.text(more[0]))
        self.assertLessEqual(len(d.text(d.find(cls="preview", inside=head)[0]).strip()), 601)

    def test_subagent_steps_are_nested_under_their_dispatch(self):
        d = doc()
        dispatch = d.by_id("s-m02")
        for nested in ("s-a1.01", "s-a1.02"):
            self.assertTrue(any(a is dispatch for a in d.by_id(nested)["ancestors"]), nested)
        for own in ("s-m01", "s-m03"):
            self.assertFalse(any(a["attrs"].get("id", "").startswith("s-") for a in d.by_id(own)["ancestors"]), own)

    def test_a_nested_agent_shows_its_name_task_numbers_and_answer(self):
        d = doc()
        block = d.find("details", cls="agent", inside=d.by_id("s-m02"))
        self.assertEqual(len(block), 1)
        self.assertIn("open", block[0]["attrs"])
        text = " ".join(d.text(block[0]).split())
        summary = " ".join(d.text(d.find("summary", inside=block[0])[0]).split())
        for part in ("a1", "findings-browser", "2 steps", "2m 48s", "300 tokens", "$0.005"):
            self.assertIn(part, summary)
        self.assertIn("List the reachable critical findings.", text)
        self.assertIn("Found 3 findings.", text)

    def test_each_step_shows_id_offset_tool_and_duration(self):
        d = doc()
        line = " ".join(d.text(d.find(cls="line", inside=d.by_id("s-m01"))[0]).split())
        self.assertEqual(line, "+0:02 m01 Bash ls -la /work/proj 3.0s")
        nested = " ".join(d.text(d.find(cls="line", inside=d.by_id("s-a1.02"))[0]).split())
        self.assertEqual(nested, "+0:20 a1.02 Bash false Error 1.0s")

    def test_sources_are_labelled(self):
        html = page()
        self.assertIn("recorded", html)
        self.assertIn("inferred", html)
        d = Doc(html)
        notes = {id: [" ".join(d.text(row).split()) for row in d.find(cls="noterow", inside=d.by_id("s-" + id))
                      if not any("agent" in d.classes(a) for a in row["ancestors"])]
                 for id in ("m01", "m03")}
        self.assertEqual(notes["m01"], ["Why List the project files recorded", "Got total 12 (+2 more lines) inferred"])
        self.assertEqual(notes["m03"], ["Why Now let me check the README. said", "Got Read 2 lines (1–2) inferred"])
        self.assertIn("recorded", d.text(d.find(cls="lede", inside=d.by_id("steps"))[0]))

    def test_a_purpose_that_only_restates_the_call_is_not_repeated(self):
        d = doc()
        text = d.text(d.by_id("s-a1.01"))
        self.assertEqual(text.count('Search for "CVE-" in src'), 1)
        self.assertNotIn("Why", text)
        self.assertIn("Got", text)

    def test_expanders_hold_the_full_input_and_result(self):
        trace = sample_trace()
        trace.actors["main"].steps[0].input = {
            "command": "cd /work/proj &&\n  make test", "description": "Run the tests",
            "timeout": 120000, "env": {"A": [1, 2]}}
        d = doc(trace)
        boxes = d.find("details", inside=d.by_id("s-m01"))
        self.assertEqual(len(boxes), 2)
        given, got = d.text(boxes[0]), d.text(boxes[1])
        self.assertIn("Input", d.text(d.find("summary", inside=boxes[0])[0]))
        self.assertIn("cd /work/proj &&\n  make test", given, "a command keeps its real line breaks")
        for part in ("command", "description", "Run the tests", "timeout", "120000", '"A": ['):
            self.assertIn(part, given)
        self.assertIn("22 B", d.text(d.find("summary", inside=boxes[1])[0]))
        self.assertEqual(d.text(d.find("pre", inside=boxes[1])[0]), "total 12\nREADME.md\nsrc")

    def test_a_shortened_result_says_so_with_its_original_size(self):
        trace = sample_trace()
        s = trace.actors["main"].steps[0]
        s.result_text, s.result_bytes, s.result_truncated = "head\n… [4983999 characters omitted] …\ntail", 5_000_000, True
        box = doc(trace)
        text = box.text(box.find("details", inside=box.by_id("s-m01"))[1])
        self.assertIn("4.8 MB", text)
        self.assertIn("shortened", text)

    def test_a_very_long_input_field_is_shortened_with_a_note(self):
        trace = sample_trace()
        trace.actors["main"].steps[0].input = {"content": "A" * 30000 + "END"}
        d = doc(trace)
        given = d.text(d.find("details", inside=d.by_id("s-m01"))[0])
        self.assertLess(len(given), 17000)
        self.assertIn("END", given)
        self.assertIn("characters left out", given)

    def test_an_empty_result_needs_no_expander(self):
        trace = sample_trace()
        s = trace.actors["main"].steps[0]
        s.result_text, s.result_bytes = "", 0
        d = doc(trace)
        self.assertEqual(len(d.find("details", inside=d.by_id("s-m01"))), 1)
        self.assertIn("No output", d.text(d.by_id("s-m01")))

    def test_unusual_endings_are_marked_in_words(self):
        trace = sample_trace()
        main = trace.actors["main"]
        main.steps[0].permission, main.steps[0].permission_reason, main.steps[0].is_error = "reject", "classifier", True
        main.steps[2].interrupted = True
        main.steps.append(step("m04", 195, 196, tool="Agent", background=True, input={"subagent_type": "x"}, result_text="ok"))
        main.steps.append(step("m05", 200, None, input={"command": "sleep 99"}))
        d = doc(trace)

        def marks(id):
            return [d.text(m).strip() for m in d.find(cls="mark", inside=d.find(cls="line", inside=d.by_id(id))[0])]
        self.assertEqual(marks("s-m01"), ["Blocked"])
        self.assertEqual(marks("s-m03"), ["Interrupted"])
        self.assertEqual(marks("s-m04"), ["Background"])
        self.assertEqual(marks("s-m05"), ["No result"])
        self.assertEqual(marks("s-a1.02"), ["Error"])
        self.assertEqual(marks("s-a1.01"), [])
        for id in ("s-m01", "s-a1.02"):
            self.assertEqual(len(d.find("svg", inside=d.find(cls="mark", inside=d.by_id(id))[0])), 1)

    def test_a_subagent_with_no_matching_call_is_still_listed(self):
        trace = sample_trace()
        trace.actors["a2"] = Actor(key="a2", kind="subagent", name="kit:troubleshooting", started=T0 + 30, ended=T0 + 40,
                                   steps=[step("a2.01", 31, 32, actor="a2", input={"command": "id"}, turn=-1)])
        d = doc(trace)
        loose = d.by_id("t-unlinked")
        self.assertIn("no matching call", d.text(loose))
        self.assertIn("troubleshooting", d.text(loose))
        self.assertEqual([s["attrs"]["id"] for s in d.find("li", cls="step", inside=loose)], ["s-a2.01"])

    def test_a_compaction_and_a_failed_request_appear_where_they_happened(self):
        trace = sample_trace()
        trace.compactions = [{"ts": T0 + 185, "trigger": "auto", "pre_tokens": 167000, "post_tokens": 12000}]
        trace.api_errors = [
            {"ts": T0 + 15, "actor": "a1", "error": "server_error", "text": "API Error: Connection lost mid-response"},
            {"ts": T0 + 204, "actor": "main", "error": "authentication_failed", "text": "Not logged in · Please run /login"}]
        d = doc(trace)
        turn = d.by_id("t-0")
        order = [(el["attrs"].get("id") or "") for el in d.find("li", inside=turn)
                 if "step" in d.classes(el) or "event" in d.classes(el)]
        self.assertEqual(order, ["s-m01", "s-m02", "s-a1.01", "e-1", "s-a1.02", "e-2", "s-m03", "e-3"])
        self.assertIn("API Error: Connection lost mid-response", d.text(d.by_id("e-1")))
        self.assertIn("Model request failed", d.text(d.by_id("e-1")))
        compacted = " ".join(d.text(d.by_id("e-2")).split())
        for part in ("Context compacted", "167,000", "12,000", "+3:05"):
            self.assertIn(part, compacted)
        self.assertIn("Not logged in", d.text(d.by_id("e-3")))
        chips = d.find(cls="chip", inside=d.by_id("evidence"))
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", inside=chips[1])], ["#e-1", "#e-3"])
        self.assertEqual([a["attrs"]["href"] for a in d.find("a", inside=chips[7])], ["#e-2"])


class TelemetryTest(unittest.TestCase):
    def table(self, trace=None):
        d = doc(trace)
        section = d.by_id("telemetry")
        table = d.find("table", inside=section)[0]
        head = [d.text(c).strip() for c in d.find("th", inside=d.find("thead", inside=table)[0])]
        rows = []
        for tr in d.find("tr", inside=d.find("tbody", inside=table)[0]):
            cells = [c for c in d.elements if c["tag"] in ("td", "th") and any(a is tr for a in c["ancestors"])]
            rows.append([" ".join(d.text(c).split()) for c in cells])
        return d, head, rows

    def test_telemetry_has_a_row_per_scope_then_the_total(self):
        d, head, rows = self.table()
        self.assertEqual(head, ["Scope", "Wall time", "Model time", "Tool time", "API calls", "Tool calls",
                                "Input", "Output", "Cache write", "Cache read", "Est. cost"])
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0][0].startswith("Main session"))
        self.assertIn("m-test", rows[0][0])
        self.assertTrue(rows[1][0].startswith("a1 findings-browser"))
        self.assertEqual(rows[2][0], "Total")
        self.assertEqual(rows[0][1:], ["3m 26s", "32s", "2m 54s", "2", "3", "1,000", "600", "0", "0", "$0.008"])
        self.assertEqual(rows[1][4:], ["1", "2", "0", "300", "0", "10,000", "$0.005"])
        self.assertEqual(rows[2][1:], ["3m 26s", "–", "–", "3", "5", "1,000", "900", "0", "10,000", "$0.013"])

    def test_the_method_note_dates_the_estimate_and_names_its_source(self):
        d = doc()
        note = d.section("telemetry")
        self.assertIn("2026-12-24", note)
        self.assertIn("https://example.test/pricing", note)
        self.assertIn("estimate", note)

    def test_unpriced_models_are_listed_and_their_rows_show_na(self):
        trace = sample_trace()
        trace.actors["a1"].calls[0].model = "mystery-1"
        trace.actors["a1"].models = ["mystery-1"]
        d, head, rows = self.table(trace)
        self.assertEqual((rows[0][-1], rows[1][-1], rows[2][-1]), ("$0.008", "n/a", "n/a"))
        self.assertIn("No price is listed for mystery-1", " ".join(d.section("telemetry").split()))

    def test_waiting_time_is_shown_on_the_main_row(self):
        d, head, rows = self.table(two_prompt_trace())
        self.assertIn("1h 03m", rows[0][1])
        self.assertIn("1h 00m waiting", rows[0][1])

    def test_what_the_harness_recorded_per_model_is_listed(self):
        trace = sample_trace()
        trace.harness_cost = {"total_usd": 0.0138, "unknown_model_cost": False, "api_ms": 30000, "tool_ms": 174000, "models": {
            "m-test": {"input": 1000, "output": 900, "cache_read": 10000, "cache_write_5m": 0, "cache_write_1h": 0,
                       "web_search": 0, "cost_usd": 0.013},
            "m-test-mini": {"input": 125179, "output": 40, "cache_read": 0, "cache_write_5m": 0, "cache_write_1h": 0,
                            "web_search": 0, "cost_usd": 0.0005}}}
        d = doc(trace)
        tables = d.find("table", inside=d.by_id("telemetry"))
        self.assertEqual(len(tables), 2)
        recorded = " ".join(d.text(tables[1]).split())
        for part in ("m-test-mini", "125,179", "$0.0005", "$0.013", "$0.0138"):
            self.assertIn(part, recorded)


class FooterTest(unittest.TestCase):
    def test_footer_shows_source_version_redactions_and_notes(self):
        trace = sample_trace()
        trace.notes = ["2 unreadable lines skipped"]
        d = doc(trace, redactions=3)
        foot = " ".join(d.text(d.find("footer")[0]).split())
        for part in (trace.source_path, "debrief " + __version__, SESSION_ID, "3 secret-looking values were replaced",
                     "2 unreadable lines skipped", "2.1.358", "/work/proj"):
            self.assertIn(part, foot)

    def test_footer_warns_when_redaction_was_turned_off(self):
        d = doc(redactions=None)
        foot = " ".join(d.text(d.find("footer")[0]).split())
        self.assertIn("Redaction was turned off", foot)
        self.assertNotIn("Nothing was redacted", foot)

    def test_one_redaction_is_singular(self):
        d = doc(redactions=1)
        self.assertIn("1 secret-looking value was replaced", " ".join(d.text(d.find("footer")[0]).split()))

    def test_footer_says_when_nothing_was_redacted(self):
        d = doc()
        foot = " ".join(d.text(d.find("footer")[0]).split())
        self.assertIn("Nothing was redacted", foot)
        self.assertNotIn("Parser notes", foot)


class HostileTextTest(unittest.TestCase):
    def hostile_trace(self, text=HOSTILE):
        trace = two_prompt_trace()
        trace.title = trace.cwd = trace.git_branch = trace.version = trace.main_agent = text
        trace.final_answer = text * 300
        trace.source_path = text
        trace.notes = [text]
        trace.narration = {"story": text, "outcome": {"status": text, "why": text}}
        trace.api_errors = [{"ts": T0 + 15, "actor": "main", "error": text, "text": text}]
        trace.compactions = [{"ts": T0 + 16, "trigger": text, "pre_tokens": text, "post_tokens": None}]
        trace.harness_cost = {"total_usd": 1.0, "models": {text: {"input": 1, "output": 1, "cost_usd": 0.5}}}
        for turn in trace.turns:
            turn.prompt = text * 200
        for actor in trace.actors.values():
            actor.name = actor.description = actor.prompt = actor.final_text = text
            actor.models = [text]
            for s in actor.steps:
                s.tool = text
                s.input = {text: text, "nested": {text: [text]}}
                s.said_before = s.recorded_purpose = s.result_text = s.permission_reason = text
                s.purpose = s.outcome = s.purpose_source = s.outcome_source = ""
        return trace

    def test_untrusted_text_is_escaped(self):
        html = page(self.hostile_trace())
        self.assertNotIn("<img src=x", html)
        self.assertIn("&lt;img src=x", html)
        d = Doc(html)
        self.assertEqual(d.find("img"), [])
        self.assertIn(HOSTILE, d.text(d.find("h1")[0]))

    def test_text_cannot_break_out_of_an_attribute(self):
        d = doc(self.hostile_trace(BREAKOUT))
        for el in d.elements:
            for name in el["attrs"]:
                self.assertFalse(name.startswith("on"), "%s on <%s>" % (name, el["tag"]))

    def test_embedded_json_cannot_close_the_script_tag(self):
        trace = sample_trace()
        hostile = "</script><script>alert(1)</script>"
        trace.actors["main"].steps[0].id = "m01" + hostile
        trace.actors["main"].steps[0].tool = "</SCRIPT>"
        trace.actors["main"].steps[0].result_text = hostile + "<!--"
        html = page(trace)
        self.assertEqual(html.count("</script>"), html.count("<script"))
        self.assertEqual(len(Doc(html).find("script")), 2)
        self.assertNotIn("</SCRIPT>", html)
        data = data_block(html)
        self.assertIn("m01" + hostile, data["steps"])
        self.assertEqual(data["steps"]["m01" + hostile]["tool"], "</SCRIPT>")

    def test_no_external_requests(self):
        trace = self.hostile_trace("see https://example.com/x and //cdn.example/y.js and http://example.org/")
        d = doc(trace)
        urls = [el["attrs"][name] for el in d.elements for name in LINK_ATTRS if el["attrs"].get(name)]
        self.assertEqual([u for u in urls if u.startswith(("http:", "https:", "//"))], [])
        self.assertTrue(urls, "the page does link within itself")
        for tag in ("link", "img", "iframe", "object", "embed", "form", "base", "video", "audio", "source"):
            self.assertEqual(d.find(tag), [], tag)
        css = "".join(d.text(s) for s in d.find("style"))
        self.assertNotIn("url(", css)
        self.assertNotIn("@import", css)

    def test_every_link_points_at_something_on_the_page(self):
        for trace in (sample_trace(), two_prompt_trace(), self.hostile_trace()):
            d = doc(trace)
            ids = {el["attrs"]["id"] for el in d.elements if "id" in el["attrs"]}
            links = [el["attrs"][name] for el in d.elements for name in ("href", "xlink:href") if el["attrs"].get(name)]
            self.assertTrue(links)
            for link in links:
                self.assertTrue(link.startswith("#"), link)
                self.assertIn(link[1:], ids)

    def test_the_page_has_no_inline_event_handlers(self):
        for el in doc().elements:
            self.assertEqual([n for n in el["attrs"] if n.startswith("on")], [])

    def test_the_only_scripts_are_the_data_and_one_block_of_code(self):
        scripts = doc().find("script")
        self.assertEqual([s["attrs"].get("type") for s in scripts], ["application/json", None])
        self.assertEqual([s["attrs"].get("src") for s in scripts], [None, None])


if __name__ == "__main__":
    unittest.main()
