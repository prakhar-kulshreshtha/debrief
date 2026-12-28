import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from debrief import baseline
from debrief.adapters import codex, load
from debrief.cli import main
from debrief.flags import collect, is_write
from debrief.mark import SENTINEL, is_marked
from tests.helpers import BASE, CODEX_ID, T, RolloutBuilder

CHILD_ID = "019f0000-dddd-7eee-8fff-0000000ch11d".replace("h", "a")
OK = "Chunk ID: 1a2b3c\nWall time: 0.2000 seconds\nProcess exited with code 0\nOriginal token count: 4\nOutput:\n"
SCRIPT = ('const results = await Promise.all([\n  tools.exec_command({"cmd":"cat \\"notes one.md\\"","workdir":"/work/proj"}),\n'
          "  tools.exec_command({cmd:'rm -rf build', yield_time_ms:1000}),\n]);\ntext(results.map(r => r.output).join('\\n'));\n")
PATCH = "*** Begin Patch\n*** Update File: src/app.py\n@@\n-x = 1\n+x = 2\n*** Add File: docs/new.md\n+hello\n*** End Patch\n"


def session(root, **kw):
    """A headless run: one prompt, a shell command, a script, a patch, an answer."""
    b = RolloutBuilder(root, **kw)
    b.started(T(0))
    b.user("<environment_context>\n  <cwd>/work/proj</cwd>\n</environment_context>", T(0.1))
    b.user("tidy the build and bump x", T(0.2))
    b.say("I'll look at what is there first.", T(1))
    b.call("call_1", "exec_command", {"cmd": "ls -la", "workdir": "/work/proj", "yield_time_ms": 1000}, T(1.5))
    b.tokens(T(1.6), input=1000, cached=600, output=50, reasoning=20)
    b.output("call_1", OK + "a.txt\nbuild\n", T(2))
    b.script("call_2", SCRIPT, T(3))
    b.tokens(T(3.1), input=2000, cached=1500, output=80)
    b.tokens(T(3.2), repeat=True)
    b.script_output("call_2", "Script completed\nWall time 0.4 seconds\nOutput:\n# notes\n", T(4))
    b.script("call_3", PATCH, T(5), name="apply_patch")
    b.script_output("call_3", "Success. Updated the following files:\nM src/app.py\nA docs/new.md\n", T(5.5))
    b.say("Done: the build folder is gone and x is 2.", T(6), phase="final_answer")
    b.tokens(T(6.1), input=2500, cached=2000, output=30)
    b.complete(T(6.2), last="Done: the build folder is gone and x is 2.")
    return b


class CodexMainTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()

    def test_the_session_itself(self):
        trace = load(session(self.tmp).path)
        self.assertEqual((trace.harness, trace.session_id, trace.cwd, trace.entrypoint, trace.version, trace.git_branch),
                         ("codex", CODEX_ID, "/work/proj", "exec", "0.149.1", "main"))
        self.assertEqual([(t.kind, t.prompt) for t in trace.turns], [("prompt", "tidy the build and bump x")])
        self.assertEqual(trace.final_answer, "Done: the build folder is gone and x is 2.")
        self.assertEqual((trace.started, trace.ended), (BASE.timestamp(), BASE.timestamp() + 6.2))
        self.assertEqual((trace.notes, trace.truncated), ([], False))
        self.assertEqual(list(trace.actors), ["main"])

    def test_every_kind_of_call_is_a_step(self):
        steps = load(session(self.tmp).path).actors["main"].steps
        self.assertEqual([(s.id, s.tool, s.tool_use_id, s.turn) for s in steps],
                         [("m01", "exec_command", "call_1", 0), ("m02", "exec", "call_2", 0), ("m03", "apply_patch", "call_3", 0)])
        self.assertEqual(steps[0].input, {"command": "ls -la", "workdir": "/work/proj", "yield_time_ms": 1000})
        self.assertEqual(steps[0].said_before, "I'll look at what is there first.")
        self.assertEqual((steps[0].started, steps[0].ended), (BASE.timestamp() + 1.5, BASE.timestamp() + 2))
        self.assertEqual(steps[0].result_text, "a.txt\nbuild\n")
        self.assertEqual(steps[1].result_text, "# notes\n")
        self.assertEqual(steps[1].input, {"script": SCRIPT, "commands": ['cat "notes one.md"', "rm -rf build"]})
        self.assertEqual(steps[2].input, {"patch": PATCH, "files": ["src/app.py", "docs/new.md"]})
        self.assertEqual([s.is_error for s in steps], [False, False, False])

    def test_tokens_are_counted_once_per_request(self):
        main_ = load(session(self.tmp).path).actors["main"]
        self.assertEqual([(c.model, c.usage.input, c.usage.cache_read, c.usage.output) for c in main_.calls],
                         [("gpt-5.6-sol", 400, 600, 50), ("gpt-5.6-sol", 500, 1500, 80), ("gpt-5.6-sol", 500, 2000, 30)])
        self.assertEqual(main_.models, ["gpt-5.6-sol"])
        self.assertEqual([c.stop_reason for c in main_.calls], ["tool_use", "tool_use", "end_turn"])

    def test_what_each_call_was_is_said_in_a_line(self):
        trace = load(session(self.tmp).path)
        baseline.apply(trace)
        steps = trace.actors["main"].steps
        self.assertEqual([baseline.describe(s) for s in steps],
                         ["ls -la", 'cat "notes one.md" (and 1 more command)', "Patch src/app.py, docs/new.md"])
        self.assertEqual(steps[0].outcome, "a.txt (+1 more line)")

    def test_writes_are_found_in_commands_scripts_and_patches(self):
        trace = load(session(self.tmp).path)
        self.assertEqual([is_write(s) for s in trace.actors["main"].steps], [False, True, True])
        signals = collect(trace)
        self.assertEqual((signals.writes, signals.ended_normally, signals.tool_errors), (2, True, 0))

    def test_a_command_or_script_that_failed_is_an_error(self):
        b = RolloutBuilder(self.tmp)
        b.user("try it", T(0))
        b.call("call_1", "exec_command", {"cmd": "false"}, T(1))
        b.output("call_1", OK.replace("code 0", "code 2") + "boom\n", T(2))
        b.script("call_2", "const r = await tools.exec_command({cmd:'nope'}); text(r.output);", T(3))
        b.script_output("call_2", "Script failed\nWall time 0.1 seconds\nOutput:\nReferenceError\n", T(4))
        b.call("call_3", "exec_command", {"cmd": "sleep 100"}, T(5))
        b.output("call_3", "aborted by user after 3.2s", T(6))
        steps = load(b.path).actors["main"].steps
        self.assertEqual([s.is_error for s in steps], [True, True, True])
        self.assertTrue(steps[2].interrupted)

    def test_what_the_harness_adds_to_the_conversation_is_not_a_prompt(self):
        b = RolloutBuilder(self.tmp, source="cli")
        b.user("<environment_context>\n<cwd>/x</cwd>\n</environment_context>", T(0))
        b.user("<recommended_plugins>\n- a\n</recommended_plugins>", T(0.1))
        b.user("first question", T(1))
        b.say("First answer.", T(2), phase="final_answer")
        b.complete(T(2.1))
        b.user("<skill>\n<name>x</name>\n<path>/p/SKILL.md</path>\nbody\n</skill>", T(3))
        b.user("<user_shell_command>\n<command>\npwd\n</command>\n<result>\nExit code: 0\nOutput:\n/x\n</result>\n</user_shell_command>", T(4))
        b.user("second question", T(5))
        b.say("Second answer.", T(6), phase="final_answer")
        b.complete(T(6.1))
        trace = load(b.path)
        self.assertEqual([(t.kind, t.prompt) for t in trace.turns],
                         [("prompt", "first question"), ("bash", "pwd"), ("prompt", "second question")])
        self.assertEqual((trace.entrypoint, trace.final_answer), ("cli", "Second answer."))

    def test_how_it_ended(self):
        b = session(self.tmp / "a")
        self.assertEqual(collect(load(b.path)).ending, "")
        b = RolloutBuilder(self.tmp / "b")
        b.user("go", T(0))
        b.call("call_1", "exec_command", {"cmd": "sleep 100"}, T(1))
        b.tokens(T(1.1), input=10, output=5)
        self.assertEqual(collect(load(b.path)).ending, "it stopped with a tool call still running")
        b.output("call_1", OK, T(2))
        self.assertEqual(collect(load(b.path)).ending, "it stopped after a tool result, before the model went on")
        b.aborted(T(3))
        self.assertEqual(collect(load(b.path)).ending, "the user interrupted it")
        b = RolloutBuilder(self.tmp / "c")
        b.user("go", T(0))
        self.assertEqual(collect(load(b.path)).ending, "the last prompt was never answered")

    def test_a_rollout_that_stops_mid_line_or_holds_odd_rows_still_loads(self):
        b = session(self.tmp)
        b.raw_line("not json")
        b.row("response_item", T(7), {"type": "function_call", "name": ["odd"], "arguments": 7, "call_id": {"a": 1}})
        b.row("event_msg", T(7), {"type": "token_count", "info": {"total_token_usage": "many"}})
        b.raw_line('{"timestamp": "' + T(8) + '", "type": "response_item", "payload": {"type": "mess')
        trace = load(b.path)
        self.assertTrue(trace.truncated)
        self.assertEqual(len(trace.actors["main"].steps), 3)
        self.assertTrue(any("skipped" in note for note in trace.notes), trace.notes)
        json.dumps(trace.to_dict(), allow_nan=False)

    @unittest.skipUnless(shutil.which("zstd"), "needs the zstd program")
    def test_a_compressed_rollout_reads_the_same(self):
        b = session(self.tmp)
        plain = load(b.path).to_dict()
        subprocess.run(["zstd", "-q", "--rm", str(b.path)], check=True)
        packed = Path(str(b.path) + ".zst")
        self.assertTrue(packed.exists() and not b.path.exists())
        again = load(packed).to_dict()
        plain.pop("source_path"), again.pop("source_path")
        self.assertEqual(again, plain)


class CodexSubAgentTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()

    def family(self, with_child=True):
        b = RolloutBuilder(self.tmp)
        b.started(T(0))
        b.user("use the findings-browser agent to list findings", T(0.1))
        b.call("call_spawn", "spawn_agent", {"agent_type": "endor-findings-browser-agent", "task_name": "reachable_findings",
                                             "message": "gAAAAABencrypted", "fork_turns": "none"}, T(1), namespace="collaboration")
        b.tokens(T(1.1), input=1000, output=40)
        b.spawned("call_spawn", CHILD_ID, "/root/reachable_findings", T(1.2))
        b.output("call_spawn", '{"task_name":"/root/reachable_findings"}', T(1.3))
        b.call("call_wait", "wait_agent", {"timeout_ms": 60000}, T(2), namespace="collaboration")
        b.output("call_wait", '{"message":"Wait completed.","timed_out":false}', T(9))
        b.say("There are 3 findings.", T(10), phase="final_answer")
        b.tokens(T(10.1), input=1500, output=20)
        b.complete(T(10.2))
        if with_child:
            c = RolloutBuilder(self.tmp, session_id=CHILD_ID, model="gpt-5.6-luna", spawned_by={
                "parent_thread_id": b.session_id, "depth": 1, "agent_path": "/root/reachable_findings",
                "agent_nickname": "Ada", "agent_role": "endor-findings-browser-agent"})
            c.started(T(2))
            c.user("<recommended_plugins>\n</recommended_plugins>", T(2))
            c.call("call_c1", "exec_command", {"cmd": "endorctl api list -r Finding"}, T(3))
            c.tokens(T(3.1), input=700, cached=200, output=60)
            c.output("call_c1", OK + "3 findings\n", T(4))
            c.say("Found 3.", T(5), phase="final_answer")
            c.tokens(T(5.1), input=900, cached=700, output=10)
            c.complete(T(5.2))
        return b

    def test_a_spawned_agent_is_its_own_actor_under_the_call_that_started_it(self):
        trace = load(self.family().path)
        self.assertEqual(sorted(trace.actors), ["a1", "main"])
        child = trace.actors["a1"]
        self.assertEqual((child.kind, child.name, child.description, child.agent_id, child.parent, child.parent_step),
                         ("subagent", "endor-findings-browser-agent", "reachable_findings", CHILD_ID, "main", "m01"))
        self.assertEqual((child.finished, child.final_text, child.models), (True, "Found 3.", ["gpt-5.6-luna"]))
        self.assertEqual([(s.id, s.tool, s.turn) for s in child.steps], [("a1.01", "exec_command", 0)])
        self.assertEqual(trace.actors["main"].steps[0].child_actor, "a1")
        self.assertEqual(sum(c.usage.output for c in child.calls), 70)
        self.assertEqual(sum(c.usage.output for c in trace.actors["main"].calls), 60)
        self.assertEqual(trace.final_answer, "There are 3 findings.")
        self.assertEqual(trace.ended, BASE.timestamp() + 10.2)

    def test_the_agent_that_was_asked_for_counts_as_invoked(self):
        trace = load(self.family().path)
        self.assertTrue(collect(trace, "findings-browser").expected_agent_invoked)
        self.assertFalse(collect(trace, "troubleshooting").expected_agent_invoked)
        baseline.apply(trace)
        self.assertEqual(baseline.describe(trace.actors["main"].steps[0]),
                         "Delegate to endor-findings-browser-agent: reachable_findings")

    def test_what_the_agent_was_told_is_not_shown_because_codex_encrypts_it(self):
        trace = load(self.family().path)
        self.assertEqual(trace.actors["a1"].prompt, "")
        self.assertEqual(trace.actors["main"].steps[0].input["message"], "(encrypted by Codex)")
        self.assertTrue(any("encrypt" in note for note in trace.notes), trace.notes)

    def test_an_agent_that_could_not_be_started_was_not_invoked(self):
        b = RolloutBuilder(self.tmp)
        b.user("use the findings-browser agent", T(0))
        b.call("call_spawn", "spawn_agent", {"agent_type": "endor-findings-browser-agent", "task_name": "x"}, T(1),
               namespace="collaboration")
        b.output("call_spawn", "Full-history forked agents inherit the parent agent type, so agent_type cannot be set.", T(2))
        trace = load(b.path)
        self.assertTrue(trace.actors["main"].steps[0].is_error)
        self.assertFalse(collect(trace, "findings-browser").expected_agent_invoked)

    def test_an_agent_whose_rollout_is_gone_is_noted(self):
        trace = load(self.family(with_child=False).path)
        self.assertEqual(sorted(trace.actors), ["main"])
        self.assertTrue(any("reachable_findings" in note and "not found" in note for note in trace.notes), trace.notes)


class CodexCliTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name).resolve()
        self.out = self.tmp / "out"

    def run_main(self, argv, stdin=""):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(stdout), redirect_stderr(stderr):
            rc = main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def test_a_rollout_gets_a_report_named_for_codex(self):
        b = session(self.tmp / "sessions")
        rc, stdout, stderr = self.run_main(["report", str(b.path), "--out", str(self.out)])
        self.assertEqual(rc, 0, stderr)
        html = Path(stdout.strip())
        self.assertEqual(html.name, "codex-%s.html" % CODEX_ID[-5:])
        page = html.read_text(encoding="utf-8")
        self.assertIn("Done: the build folder is gone and x is 2.", page)
        self.assertIn("Codex", page)
        self.assertIn("headless", page)
        record = json.loads(html.with_name(html.name[:-5] + ".trace.json").read_text(encoding="utf-8"))
        self.assertEqual((record["harness"], record["session_id"]), ("codex", CODEX_ID))

    def test_a_session_is_found_by_its_id_among_codex_sessions_too(self):
        b = session(self.tmp / "sessions")
        empty = self.tmp / "projects"
        empty.mkdir()
        base = ["--projects-dir", str(empty), "--codex-dir", str(self.tmp / "sessions"), "--out", str(self.out)]
        rc, stdout, stderr = self.run_main(["report", "0c0de5"] + base)
        self.assertEqual(rc, 0, stderr)
        self.assertEqual(Path(stdout.strip()).name, "codex-%s.html" % CODEX_ID[-5:])
        self.assertEqual(self.run_main(["report", "nothing-like-it"] + base)[0], 3)

    def test_last_finds_the_newest_session_of_either_harness_started_here(self):
        here = self.tmp / "work"
        here.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(str(here))
        b = session(self.tmp / "sessions", cwd=os.getcwd())
        session(self.tmp / "sessions", session_id=CHILD_ID, cwd="/somewhere/else")
        empty = self.tmp / "projects"
        empty.mkdir()
        rc, stdout, stderr = self.run_main(["report", "--last", "--projects-dir", str(empty),
                                            "--codex-dir", str(self.tmp / "sessions")])
        self.assertEqual(rc, 0, stderr)
        self.assertEqual(Path(stdout.strip()).name, "codex-%s.html" % b.session_id[-5:])

    def test_the_mark_is_the_skill_being_loaded(self):
        b = session(self.tmp / "a")
        self.assertFalse(is_marked(b.path))
        b.user("what is %s?" % SENTINEL, T(7))
        b.say("It is the line %s." % SENTINEL, T(8))
        self.assertFalse(is_marked(b.path))
        b.user("<skill>\n<name>debrief</name>\n<path>/p/skills/debrief/SKILL.md</path>\n# Debrief\n\n%s\n</skill>" % SENTINEL, T(9))
        self.assertTrue(is_marked(b.path))
        c = session(self.tmp / "b")
        c.call("call_9", "exec_command", {"cmd": "cat /p/skills/debrief/SKILL.md"}, T(7))
        c.output("call_9", OK + "# Debrief\n\n%s\n" % SENTINEL, T(8))
        self.assertTrue(is_marked(c.path))

    def test_the_stop_hook_builds_the_report_for_a_marked_session(self):
        work = self.tmp / "work"
        work.mkdir()
        b = session(self.tmp / "sessions", cwd=str(work))
        b.user("<skill>\n<name>debrief</name>\n<path>/p/SKILL.md</path>\n%s\n</skill>" % SENTINEL, T(7))
        event = json.dumps({"session_id": b.session_id, "rollout_path": str(b.path), "cwd": str(work), "hook_event_name": "Stop"})
        clean = {k: v for k, v in os.environ.items() if not k.startswith("DEBRIEF_")}
        with mock.patch.dict(os.environ, clean, clear=True):
            rc, stdout, stderr = self.run_main(["hook", "--harness", "codex"], stdin=event)
        self.assertEqual((rc, stdout, stderr), (0, "", ""))
        deadline = time.time() + 15
        found = []
        while time.time() < deadline and not found:
            found = sorted((work / "results").glob("*/*.html"))
            time.sleep(0.1)
        self.assertEqual([p.name for p in found], ["codex-%s.html" % CODEX_ID[-5:]])


if __name__ == "__main__":
    unittest.main()
