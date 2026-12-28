import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

from debrief import __version__
from debrief.cli import agent_slug, main, report_paths
from debrief.model import Actor, Trace
from tests.helpers import BASE, SESSION_ID, T, TranscriptBuilder, text, tool_use, usage

DAY = datetime.fromtimestamp(BASE.timestamp()).strftime("%Y-%m-%d")  # the session's start, in local time
ID_A = "11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
ID_B = "11112222-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
SECRET = "hunter2" + "A1b2C3d4"  # built at run time so no secret-shaped string sits in the repository
NAME = "claude-findings-browser-55555"


def session(root, session_id=SESSION_ID, cwd="/work/proj", command="ls -la", returned="ok"):
    """A headless run that hands its task to one sub-agent, which runs one command."""
    b = TranscriptBuilder(root, session_id=session_id, cwd=cwd, entrypoint="sdk-cli")
    b.prompt("use the findings-browser agent to list findings", T(0))
    b.assistant("msg_1", [text("Delegating."), tool_use("toolu_1", "Agent", {
        "subagent_type": "kit:findings-browser", "description": "List findings", "prompt": "List them."})],
        T(1), usage=usage(input=100, output=50))
    b.call_started("toolu_1", "Agent", T(1.5))
    sub = b.subagent("abc123", "kit:findings-browser", "toolu_1", description="List findings")
    sub.prompt("List them.", T(2), origin=None)
    sub.assistant("msg_s1", [tool_use("toolu_s1", "Bash", {"command": command, "description": "Run it"})],
                  T(3), usage=usage(output=20))
    sub.result("toolu_s1", returned, T(4))
    sub.assistant("msg_s2", [text("Found 3.")], T(5), usage=usage(output=5))
    b.result("toolu_1", "Found 3.", T(6))
    b.assistant("msg_2", [text("There are 3 findings.")], T(7), usage=usage(output=10))
    return b


class CliTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()
        self.out = self.tmp / "out"

    def run_main(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def written(self, out=None):
        found = sorted(p for p in (out or self.out).rglob("*") if p.is_file())
        return [p for p in found if p.suffix == ".html"], [p for p in found if p.name.endswith(".trace.json")], found

    # -- names ---------------------------------------------------------------------------

    def test_agent_slug(self):
        self.assertEqual(agent_slug(["kit:findings-browser", "kit:troubleshooting"]), "findings-browser_troubleshooting")
        self.assertEqual(agent_slug(["a", "b", "c", "d", "e"]), "a_b_c_plus-2")

    def test_agent_slug_names_each_agent_once_and_only_in_safe_characters(self):
        self.assertEqual(agent_slug(["general-purpose", "kit:general-purpose", "general-purpose"]), "general-purpose")
        self.assertEqual(agent_slug(["my agent/v2!!", "", "../../etc"]), "my-agent-v2_..-..-etc")
        self.assertEqual(agent_slug([]), "")
        long = agent_slug(["x" * 50, "y" * 50])
        self.assertLessEqual(len(long), 60)
        self.assertNotIn("/", agent_slug(["a/b", "c\\d", "e\x00f"]))

    def test_report_paths_follow_the_naming_rules(self):
        trace = Trace(harness="claude", session_id=SESSION_ID, started=BASE.timestamp(), cwd="/no/such/dir")
        trace.actors = {"main": Actor(key="main", kind="main", name="main"),
                        "a1": Actor(key="a1", kind="subagent", name="kit:findings-browser"),
                        "a2": Actor(key="a2", kind="subagent", name="kit:findings-browser")}
        html, record = report_paths(trace, self.out)
        self.assertEqual(html, self.out / DAY / (NAME + ".html"))
        self.assertEqual(record, self.out / DAY / (NAME + ".trace.json"))
        trace.actors = {"main": trace.actors["main"]}
        self.assertEqual(report_paths(trace, self.out)[0], self.out / DAY / "claude-55555.html")

    def test_out_defaults_to_results_beside_the_work_or_else_here(self):
        trace = Trace(harness="claude", session_id=SESSION_ID, started=BASE.timestamp(), cwd=str(self.tmp))
        self.assertEqual(report_paths(trace, None)[0], self.tmp / "results" / DAY / "claude-55555.html")
        trace.cwd = str(self.tmp / "gone")
        self.assertEqual(report_paths(trace, None)[0], Path.cwd() / "results" / DAY / "claude-55555.html")

    def test_a_session_run_as_an_agent_is_named_for_that_agent_first(self):
        b = session(self.tmp / "proj")
        b.raw({"type": "agent-setting", "agentSetting": "kit:continuous-pentesting", "sessionId": SESSION_ID})
        rc, stdout, _ = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual(rc, 0)
        self.assertEqual(Path(stdout.strip()).name, "claude-continuous-pentesting_findings-browser-55555.html")

    # -- the report command --------------------------------------------------------------

    def test_report_writes_both_files_with_expected_names(self):
        b = session(self.tmp / "proj")
        rc, stdout, stderr = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual(rc, 0, stderr)
        html = self.out / DAY / (NAME + ".html")
        self.assertTrue(html.exists())
        self.assertTrue((self.out / DAY / (NAME + ".trace.json")).exists())
        self.assertEqual(stdout, str(html) + "\n")
        page = html.read_text(encoding="utf-8")
        self.assertTrue(page.lower().startswith("<!doctype html>"))
        self.assertIn("There are 3 findings.", page)
        self.assertEqual(len(self.written()[2]), 2, "nothing but the two files is left behind")

    def test_building_twice_replaces_the_report(self):
        b = session(self.tmp / "proj")
        self.run_main(["report", str(b.path), "--out", str(self.out)])
        rc, _, _ = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.written()[2]), 2)

    def test_trace_json_round_trips(self):
        b = session(self.tmp / "proj")
        b.raw({"type": "session-owner", "sessionId": SESSION_ID, "accountUuid": "acct-0000-owner", "orgUuid": "org-0000-owner"})
        self.run_main(["report", str(b.path), "--out", str(self.out), "--expect-agent", "findings-browser"])
        raw = (self.out / DAY / (NAME + ".trace.json")).read_text(encoding="utf-8")
        record = json.loads(raw)
        trace = Trace.from_dict(record)
        self.assertEqual(trace.session_id, SESSION_ID)
        self.assertEqual(sorted(trace.actors), ["a1", "main"])
        self.assertEqual(trace.actors["a1"].steps[0].input["command"], "ls -la")
        self.assertEqual(trace.final_answer, "There are 3 findings.")
        self.assertEqual(record["debrief"], {"version": __version__, "schema": 1, "expect_agent": "findings-browser",
                                             "redacted": True, "redactions": 0})
        html = (self.out / DAY / (NAME + ".html")).read_text(encoding="utf-8")
        for text_ in (raw, html):
            self.assertNotIn("acct-0000-owner", text_)
            self.assertNotIn("org-0000-owner", text_)

    def test_secrets_are_redacted_by_default_and_kept_with_flag(self):
        b = session(self.tmp / "proj", command="export API_TOKEN=%s && ./run" % SECRET)
        self.assertEqual(self.run_main(["report", str(b.path), "--out", str(self.out)])[0], 0)
        for path in self.written()[2]:
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(SECRET, content, path.name)
            self.assertIn("[redacted:secret-assignment]", content, path.name)
        kept = self.tmp / "kept"
        self.assertEqual(self.run_main(["report", str(b.path), "--out", str(kept), "--no-redact"])[0], 0)
        htmls, records, _ = self.written(kept)
        self.assertIn(SECRET, htmls[0].read_text(encoding="utf-8"))
        self.assertIn("Redaction was turned off", htmls[0].read_text(encoding="utf-8"))
        record = json.loads(records[0].read_text(encoding="utf-8"))
        self.assertIn(SECRET, json.dumps(record))
        self.assertEqual((record["debrief"]["redacted"], record["debrief"]["redactions"]), (False, None))

    def test_expect_agent_reaches_the_evidence(self):
        b = session(self.tmp / "proj")
        self.run_main(["report", str(b.path), "--out", str(self.out), "--expect-agent", "troubleshooting"])
        self.assertIn("troubleshooting", self.written()[0][0].read_text(encoding="utf-8").split('id="evidence"')[1][:3000])

    def test_report_exit_codes(self):
        p = self.tmp / "projects"
        a = TranscriptBuilder(p / "-work-a", session_id=ID_A, cwd="/work/a")
        b = TranscriptBuilder(p / "-work-b", session_id=ID_B, cwd="/work/b")
        a.prompt("x", T(0))
        b.prompt("y", T(0))
        rc, stdout, stderr = self.run_main(["report", "nope", "--projects-dir", str(p), "--out", str(self.out)])
        self.assertEqual((rc, stdout), (3, ""))
        self.assertIn("nope", stderr)
        rc, stdout, stderr = self.run_main(["report", "1111", "--projects-dir", str(p), "--out", str(self.out)])  # two matches
        self.assertEqual((rc, stdout), (3, ""))
        self.assertIn(str(a.path), stderr)
        self.assertIn(str(b.path), stderr)
        self.assertFalse(self.out.exists())

    def test_bad_usage_is_exit_2(self):
        b = session(self.tmp / "proj")
        for argv in ([], ["report"], ["report", str(b.path), "--last"], ["frobnicate"], ["report", "--no-such-flag"]):
            rc, stdout, stderr = self.run_main(argv)
            self.assertEqual((rc, stdout), (2, ""), argv)
            self.assertTrue(stderr.strip(), argv)

    def test_help_and_version_are_not_errors(self):
        rc, stdout, _ = self.run_main(["--help"])
        self.assertEqual(rc, 0)
        self.assertIn("report", stdout)
        rc, stdout, _ = self.run_main(["--version"])
        self.assertEqual((rc, stdout.strip()), (0, "debrief " + __version__))

    def test_last_picks_newest_for_cwd(self):
        here = self.tmp / "work"
        here.mkdir()
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(str(here))
        cwd = os.getcwd()
        p = self.tmp / "projects"
        old = session(p / "-work", session_id=ID_A, cwd=cwd)
        new = session(p / "-work", session_id=ID_B, cwd=cwd)
        other = session(p / "-elsewhere", session_id=SESSION_ID, cwd="/work/elsewhere")
        os.utime(str(old.path), (1000, 1000))
        os.utime(str(new.path), (2000, 2000))
        os.utime(str(other.path), (3000, 3000))
        rc, stdout, stderr = self.run_main(["report", "--last", "--projects-dir", str(p)])
        self.assertEqual(rc, 0, stderr)
        self.assertEqual(Path(stdout.strip()), Path(cwd) / "results" / DAY / ("claude-findings-browser-%s.html" % ID_B[-5:]))
        self.assertTrue(Path(stdout.strip()).exists())

    def test_last_with_no_session_here_is_exit_3(self):
        here = self.tmp / "empty"
        here.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(str(here))
        rc, stdout, stderr = self.run_main(["report", "--last", "--projects-dir", str(self.tmp / "projects")])
        self.assertEqual((rc, stdout), (3, ""))
        self.assertTrue(stderr.strip())

    # -- sessions that are hard to pin down ---------------------------------------------------

    def test_a_transcript_with_nothing_in_it_still_gets_a_report(self):
        empty = self.tmp / "proj" / "0000aaaa-bbbb-cccc-dddd-eeeeeeee9999.jsonl"
        empty.parent.mkdir(parents=True)
        empty.write_text("", encoding="utf-8")
        rc, stdout, stderr = self.run_main(["report", str(empty), "--out", str(self.out)])
        self.assertEqual(rc, 0, stderr)
        htmls, records, files = self.written()
        self.assertEqual((len(htmls), len(records), len(files)), (1, 1, 2))
        self.assertEqual(htmls[0].name, "claude-e9999.html")
        self.assertEqual(htmls[0].parent.name, datetime.fromtimestamp(empty.stat().st_mtime).strftime("%Y-%m-%d"))

    def test_a_file_that_is_not_a_transcript_still_gets_a_page_and_a_safe_name(self):
        odd = self.tmp / "proj" / "notes about $(rm -rf) things.jsonl"
        odd.parent.mkdir(parents=True)
        odd.write_text("this is not json\n{\"neither\": \"is this a transcript row\"}\n", encoding="utf-8")
        rc, _, stderr = self.run_main(["report", str(odd), "--out", str(self.out)])
        self.assertEqual(rc, 0, stderr)
        html = self.written()[0][0]
        self.assertRegex(html.name, r"^claude-[A-Za-z0-9]{1,5}\.html$")

    def test_text_that_cannot_be_encoded_does_not_stop_the_report(self):
        b = session(self.tmp / "proj", returned="half a pair \ud83d then more")
        rc, _, stderr = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual(rc, 0, stderr)
        htmls, records, _ = self.written()
        self.assertIn("then more", htmls[0].read_text(encoding="utf-8"))
        self.assertIn("then more", Trace.from_dict(json.loads(records[0].read_text(encoding="utf-8"))).actors["a1"].steps[0].result_text)

    def test_a_folder_that_cannot_be_written_is_reported_not_raised(self):
        b = session(self.tmp / "proj")
        blocker = self.tmp / "blocker"
        blocker.write_text("a file where the output folder should go", encoding="utf-8")
        rc, stdout, stderr = self.run_main(["report", str(b.path), "--out", str(blocker / "out")])
        self.assertEqual((rc, stdout), (1, ""))
        self.assertIn("could not write", stderr)

    # -- what must never end in a traceback ----------------------------------------------------

    def test_a_reference_no_path_could_be_is_a_session_not_found(self):
        p = self.tmp / "projects"
        p.mkdir()
        for ref in ("~no-such-user-debrief/x", "a" * 5000, "bad\x00ref"):
            rc, stdout, stderr = self.run_main(["report", ref, "--projects-dir", str(p), "--out", str(self.out)])
            self.assertEqual((rc, stdout), (3, ""), ref[:24])
            self.assertTrue(stderr.startswith("debrief: "), stderr[:200])

    def test_a_folder_named_for_a_user_who_does_not_exist_is_reported_not_raised(self):
        b = session(self.tmp / "proj")
        for argv in (["report", "x", "--projects-dir", "~no-such-user-debrief/p"],
                     ["report", str(b.path), "--out", "~no-such-user-debrief/out"]):
            rc, stdout, stderr = self.run_main(argv)
            self.assertEqual((rc, stdout), (1, ""), argv)
            self.assertTrue(stderr.startswith("debrief: "), stderr[:200])
            self.assertNotIn("Traceback", stderr)

    def test_a_price_table_that_cannot_be_used_is_reported_not_raised(self):
        b = session(self.tmp / "proj")
        bad = self.tmp / "prices.json"
        bad.write_text("{not json", encoding="utf-8")
        with mock.patch.dict(os.environ, {"DEBRIEF_PRICING": str(bad)}):
            rc, stdout, stderr = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual((rc, stdout), (1, ""))
        self.assertTrue(stderr.startswith("debrief: "), stderr[:200])
        self.assertIn(str(bad), stderr)
        self.assertFalse(self.out.exists(), "nothing is written when the report cannot be finished")

    def test_a_fault_in_the_builder_names_the_session_and_the_place_instead_of_a_traceback(self):
        b = session(self.tmp / "proj")
        with mock.patch("debrief.cli.render_report", side_effect=KeyError("boom")):
            rc, stdout, stderr = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual((rc, stdout), (1, ""))
        self.assertTrue(stderr.startswith("debrief: "), stderr[:200])
        self.assertIn(str(b.path), stderr)
        self.assertIn("KeyError", stderr)
        self.assertRegex(stderr, r"\w+\.py:\d+")
        self.assertNotIn("Traceback", stderr)
        self.assertEqual(len(stderr.strip().splitlines()), 1)

    # -- two sessions, one name ------------------------------------------------------------------

    def test_two_sessions_whose_ids_end_alike_each_keep_their_report(self):
        id_one, id_two = "aaaaaaaa-0000-4000-8000-000000055555", "bbbbbbbb-0000-4000-8000-000001155555"
        one = session(self.tmp / "p1", session_id=id_one)
        two = session(self.tmp / "p2", session_id=id_two)
        first = Path(self.run_main(["report", str(one.path), "--out", str(self.out)])[1].strip())
        second = Path(self.run_main(["report", str(two.path), "--out", str(self.out)])[1].strip())
        self.assertEqual(first.name, NAME + ".html")
        self.assertEqual(second.name, "claude-findings-browser-01155555.html")

        def owners():
            return {p.name: json.loads(p.read_text(encoding="utf-8"))["session_id"] for p in self.written()[1]}

        want = {NAME + ".trace.json": id_one, "claude-findings-browser-01155555.trace.json": id_two}
        self.assertEqual(owners(), want)
        for b, was in ((two, second), (one, first)):  # building either again replaces its own report only
            rc, stdout, _ = self.run_main(["report", str(b.path), "--out", str(self.out)])
            self.assertEqual((rc, Path(stdout.strip())), (0, was))
        self.assertEqual(owners(), want)
        self.assertEqual(len(self.written()[2]), 4)

    def test_two_files_with_no_session_id_and_one_name_each_keep_their_report(self):
        for folder, words in (("one", "first"), ("two", "second")):
            odd = self.tmp / folder / "notes.jsonl"
            odd.parent.mkdir(parents=True)
            odd.write_text("%s file, not a transcript\n" % words, encoding="utf-8")
            os.utime(str(odd), (BASE.timestamp(), BASE.timestamp()))
            self.assertEqual(self.run_main(["report", str(odd), "--out", str(self.out)])[0], 0)
        self.assertEqual(len(self.written()[0]), 2)
        self.assertEqual(sorted(json.loads(p.read_text(encoding="utf-8"))["source_path"] for p in self.written()[1]),
                         [str(self.tmp / "one" / "notes.jsonl"), str(self.tmp / "two" / "notes.jsonl")])

    def test_a_name_held_by_something_that_is_not_a_report_is_simply_used(self):
        b = session(self.tmp / "proj")
        folder = self.out / DAY
        folder.mkdir(parents=True)
        (folder / (NAME + ".trace.json")).write_text("not json at all", encoding="utf-8")
        rc, stdout, stderr = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual((rc, Path(stdout.strip()).name), (0, NAME + ".html"), stderr)
        self.assertEqual(json.loads((folder / (NAME + ".trace.json")).read_text(encoding="utf-8"))["session_id"], SESSION_ID)


if __name__ == "__main__":
    unittest.main()
