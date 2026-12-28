import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from debrief.cli import main
from debrief.adapters.claude import load
from debrief.mark import CLOSING, SENTINEL, is_marked
from tests.helpers import SESSION_ID, T, TranscriptBuilder, text, tool_use, usage

PLUGIN = Path(__file__).resolve().parent.parent / "plugins" / "debrief"
SKILL = "Base directory for this skill: /plugins/debrief/skills/debrief\n\n# Debrief\n\n%s\n\nFinish the task." % SENTINEL


def session(root, marked=None, cwd="/work/proj"):
    """One prompt, one command, one answer. `marked` says how the skill got loaded, if it did."""
    b = TranscriptBuilder(root, cwd=cwd, entrypoint="sdk-cli")
    b.prompt("list the files, then run the debrief skill", T(0))
    b.assistant("msg_1", [tool_use("toolu_1", "Bash", {"command": "ls", "description": "List files"})],
                T(1), usage=usage(output=20))
    b.result("toolu_1", "a.txt", T(2))
    if marked == "by the model":
        b.assistant("msg_2", [tool_use("toolu_2", "Skill", {"skill": "debrief:debrief"})], T(3), usage=usage(output=5))
        b.result("toolu_2", "Launching skill: debrief:debrief", T(3.1))
        b.raw({"type": "user", "isMeta": True, "sourceToolUseID": "toolu_2", "sessionId": b.session_id, "cwd": cwd,
               "timestamp": T(3.2), "message": {"role": "user", "content": [{"type": "text", "text": SKILL}]}})
    elif marked == "by a typed command":
        b.prompt("<command-name>/debrief:debrief</command-name>\n<command-message>debrief:debrief</command-message>",
                 T(3), origin=None)
        b.raw({"type": "user", "isMeta": True, "sessionId": b.session_id, "cwd": cwd, "timestamp": T(3.2),
               "message": {"role": "user", "content": [{"type": "text", "text": SKILL}]}})
    b.assistant("msg_3", [text("One file: a.txt.")], T(4), usage=usage(output=10))
    return b


class MarkTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()

    def test_a_session_that_loaded_the_skill_is_marked(self):
        self.assertTrue(is_marked(session(self.tmp / "a", "by the model").path))
        self.assertTrue(is_marked(session(self.tmp / "b", "by a typed command").path))

    def test_a_session_that_never_loaded_it_is_not(self):
        self.assertFalse(is_marked(session(self.tmp / "a").path))

    def test_talking_about_the_mark_does_not_set_it(self):
        b = session(self.tmp / "a")
        b.prompt("what does %s mean?" % SENTINEL, T(5))
        b.assistant("msg_4", [tool_use("toolu_4", "Bash", {"command": "grep -r '%s' ." % SENTINEL})], T(6))
        b.result("toolu_4", "skills/debrief/SKILL.md: %s" % SENTINEL, T(7))
        b.assistant("msg_5", [text("It is the line %s in the skill." % SENTINEL)], T(8))
        self.assertFalse(is_marked(b.path))

    def test_a_file_that_is_missing_or_not_a_transcript_is_not_marked(self):
        self.assertFalse(is_marked(self.tmp / "nope.jsonl"))
        odd = self.tmp / "odd.jsonl"
        odd.write_text("not json %s\n[1, 2]\n" % SENTINEL, encoding="utf-8")
        self.assertFalse(is_marked(odd))

    def test_the_skill_carries_the_mark_the_engine_looks_for(self):
        skill = (PLUGIN / "skills" / "debrief" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn(SENTINEL, skill)
        self.assertIn("`%s`" % CLOSING, skill)
        self.assertTrue(skill.startswith("---\nname: debrief\n"))


class AnswerTest(unittest.TestCase):
    """The skill has the model end on a line about the report. That line is not the session's answer."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()

    def ending(self, *last_messages):
        b = TranscriptBuilder(self.tmp / "proj")
        b.prompt("count the files", T(0))
        for n, said in enumerate(last_messages):
            b.assistant("msg_%d" % n, [text(said)], T(1 + n), usage=usage(output=5))
        return load(b.path).final_answer

    def test_the_closing_line_is_left_off_the_answer(self):
        self.assertEqual(self.ending("There are 3 files.\n\n" + CLOSING), "There are 3 files.")
        self.assertEqual(self.ending("There are 3 files.\n\nDebrief: a report of this session will be written to out/ when it ends."),
                         "There are 3 files.")

    def test_when_the_last_message_is_only_that_line_the_answer_is_the_one_before(self):
        self.assertEqual(self.ending("There are 3 files.", CLOSING), "There are 3 files.")
        self.assertEqual(self.ending("There are 3 files.", "  %s\n" % CLOSING), "There are 3 files.")

    def test_with_nothing_before_it_the_line_stands(self):
        self.assertEqual(self.ending(CLOSING), CLOSING)

    def test_an_answer_that_merely_talks_about_a_debrief_is_untouched(self):
        said = "Debrief: a report of this session was requested.\nHere it is: 3 files."
        self.assertEqual(self.ending(said), said)
        self.assertEqual(self.ending("First.", "Second, the real answer."), "Second, the real answer.")


class HookTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()
        self.work = self.tmp / "work"
        self.work.mkdir()

    def fire(self, payload, env=None, harness="claude"):
        """Run the hook the way the harness does: the event as JSON on stdin."""
        stdin = io.StringIO(payload if isinstance(payload, str) else json.dumps(payload))
        stdout, stderr = io.StringIO(), io.StringIO()
        clean = {k: v for k, v in os.environ.items() if not k.startswith("DEBRIEF_")}
        clean.update(env or {})
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch("sys.stdin", stdin), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            started = time.perf_counter()
            rc = main(["hook", "--harness", harness])
        return rc, stdout.getvalue(), stderr.getvalue(), time.perf_counter() - started

    def event(self, b):
        return {"session_id": b.session_id, "transcript_path": str(b.path), "cwd": str(self.work),
                "hook_event_name": "SessionEnd", "reason": "other"}

    def reports(self, out=None, wait=15.0):
        """The reports under `out`, waiting for the build the hook left running."""
        out = out or self.work / "results"
        deadline = time.time() + wait
        while time.time() < deadline:
            found = sorted(out.glob("*/*.html")) if out.is_dir() else []
            if found:
                return found
            time.sleep(0.1)
        return []

    def test_a_marked_session_gets_its_report_after_the_hook_has_returned(self):
        b = session(self.tmp / "proj", "by the model", cwd=str(self.work))
        rc, stdout, stderr, took = self.fire(self.event(b))
        self.assertEqual((rc, stdout, stderr), (0, "", ""))
        self.assertLess(took, 1.0, "the harness gives a session-end hook about a second")
        found = self.reports()
        self.assertEqual([p.name for p in found], ["claude-%s.html" % SESSION_ID[-5:]])
        self.assertIn("One file: a.txt.", found[0].read_text(encoding="utf-8"))
        log = self.work / "results" / ".debrief" / ("%s.log" % SESSION_ID[-5:])
        self.assertTrue(log.exists())
        self.assertIn(str(found[0]), log.read_text(encoding="utf-8"))

    def test_a_session_that_is_not_marked_is_left_alone(self):
        b = session(self.tmp / "proj", cwd=str(self.work))
        rc, stdout, stderr, _ = self.fire(self.event(b))
        self.assertEqual((rc, stdout, stderr), (0, "", ""))
        self.assertEqual(self.reports(wait=1.5), [])
        self.assertFalse((self.work / "results").exists())

    def test_every_session_is_reported_when_asked_through_the_environment(self):
        b = session(self.tmp / "proj", cwd=str(self.work))
        rc, _, _, _ = self.fire(self.event(b), env={"DEBRIEF_ALWAYS": "1"})
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.reports()), 1)

    def test_reports_go_where_the_environment_says(self):
        b = session(self.tmp / "proj", "by a typed command", cwd=str(self.work))
        out = self.tmp / "elsewhere"
        self.fire(self.event(b), env={"DEBRIEF_OUT": str(out)})
        self.assertEqual(len(self.reports(out)), 1)
        self.assertTrue((out / ".debrief" / ("%s.log" % SESSION_ID[-5:])).exists())
        self.assertFalse((self.work / "results").exists())

    def test_whatever_the_harness_sends_the_hook_never_fails_the_session(self):
        b = session(self.tmp / "proj", "by the model", cwd=str(self.work))
        for payload in ("", "not json", "[]", "null", json.dumps({"transcript_path": 7}),
                        json.dumps({"transcript_path": str(self.tmp / "gone.jsonl")}),
                        json.dumps({"session_id": b.session_id})):
            rc, stdout, stderr, _ = self.fire(payload)
            self.assertEqual((rc, stdout, stderr), (0, "", ""), payload)
        self.assertEqual(self.reports(wait=1.0), [])

    def test_a_build_that_fails_leaves_its_reason_in_the_log(self):
        b = session(self.tmp / "proj", "by the model", cwd=str(self.work))
        bad = self.tmp / "prices.json"
        bad.write_text("{not json", encoding="utf-8")
        rc, _, _, _ = self.fire(self.event(b), env={"DEBRIEF_PRICING": str(bad)})
        self.assertEqual(rc, 0)
        log = self.work / "results" / ".debrief" / ("%s.log" % SESSION_ID[-5:])
        deadline = time.time() + 15
        while time.time() < deadline and not (log.exists() and log.read_text(encoding="utf-8").strip()):
            time.sleep(0.1)
        self.assertIn("price table", log.read_text(encoding="utf-8"))
        self.assertEqual(self.reports(wait=0.5), [])


class SettleTest(unittest.TestCase):
    def test_a_transcript_nobody_is_writing_is_read_at_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = session(Path(tmp) / "proj")
            os.utime(str(b.path), (1000, 1000))
            out = Path(tmp) / "out"
            started = time.perf_counter()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main(["report", str(b.path), "--out", str(out), "--settle", "2"])
            self.assertEqual(rc, 0)
            self.assertLess(time.perf_counter() - started, 1.0)

    def test_a_transcript_just_written_is_given_a_moment(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = session(Path(tmp) / "proj")
            out = Path(tmp) / "out"
            started = time.perf_counter()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = main(["report", str(b.path), "--out", str(out), "--settle", "0.4"])
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(time.perf_counter() - started, 0.3)
            self.assertLess(time.perf_counter() - started, 3.0)


if __name__ == "__main__":
    unittest.main()
