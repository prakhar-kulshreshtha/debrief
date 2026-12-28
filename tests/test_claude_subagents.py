import tempfile
import unittest
from pathlib import Path

from debrief.adapters.claude import load
from debrief.model import parse_ts
from tests.helpers import T, TranscriptBuilder, text, tool_use, usage


class SubagentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.b = TranscriptBuilder(Path(self.tmp.name))

    def dispatch(self, builder, tool_use_id, sec, agent_type="kit:findings-browser",
                 prompt="List reachable findings for project X", msg_id=None):
        builder.assistant(msg_id or "msg_" + tool_use_id, [tool_use(tool_use_id, "Agent", {
            "subagent_type": agent_type, "description": "List findings", "prompt": prompt})], T(sec))

    def work(self, sub, start, prefix="s"):
        """A sub-agent that is prompted, makes two calls and answers."""
        sub.prompt("List reachable findings for project X", T(start), origin=None)
        sub.assistant(prefix + "msg_1", [tool_use(prefix + "toolu_1", "Bash", {"command": "q1"})],
                      T(start + 1), usage=usage(output=100))
        sub.result(prefix + "toolu_1", "rows", T(start + 2))
        sub.assistant(prefix + "msg_2", [tool_use(prefix + "toolu_2", "Bash", {"command": "q2"})],
                      T(start + 3), usage=usage(output=200))
        sub.result(prefix + "toolu_2", "rows", T(start + 4))
        sub.assistant(prefix + "msg_3", [text("Found 3.")], T(start + 5), usage=usage())

    def test_subagent_linked_by_tool_use_id(self):
        self.b.prompt("use the findings agent", T(0))
        self.dispatch(self.b, "toolu_1", 1)
        self.work(self.b.subagent("abc", "kit:findings-browser", "toolu_1", description="List findings"), 2)
        self.b.result("toolu_1", "Found 3.", T(8))
        trace = load(self.b.path)
        self.assertEqual(list(trace.actors), ["main", "a1"])
        a1 = trace.actors["a1"]
        self.assertEqual((a1.name, a1.parent, a1.parent_step), ("kit:findings-browser", "main", "m01"))
        self.assertEqual(trace.actors["main"].steps[0].child_actor, "a1")
        self.assertEqual([s.id for s in a1.steps], ["a1.01", "a1.02"])
        self.assertEqual(a1.prompt, "List reachable findings for project X")
        self.assertEqual(sum(c.usage.output for c in a1.calls), 300)
        self.assertEqual((a1.kind, a1.agent_id, a1.description, a1.finished, a1.final_text),
                         ("subagent", "abc", "List findings", True, "Found 3."))
        self.assertEqual([(s.actor, s.turn) for s in a1.steps], [("a1", 0), ("a1", 0)])
        self.assertEqual((a1.started, a1.ended), (parse_ts(T(2)), parse_ts(T(7))))
        self.assertEqual(len(trace.turns), 1)

    def fork(self, parallel=False):
        """A session that forks itself. The fork's transcript opens by quoting the request that made it."""
        fork_call = tool_use("toolu_fork", "Agent", {"subagent_type": "fork", "description": "Check the other half",
                                                     "prompt": "Check the second half of the list."})
        blocks = [text("Splitting the work."), fork_call]
        if parallel:
            blocks.append(tool_use("toolu_side", "Bash", {"command": "ls"}))
        spent = usage(output=200, w1h=50000)
        self.b.prompt("check the whole list", T(0))
        self.b.assistant("msg_m1", blocks, T(1), usage=spent)
        sub = self.b.subagent("f0rk", "fork", "toolu_fork", description="Check the other half",
                              isFork=True, requestShape="background")
        sub.raw({"type": "fork-context-ref", "parentSessionId": self.b.session_id, "parentLastUuid": "uuid-main-0002",
                 "contextLength": 2, "agentId": "f0rk"})
        sub.assistant("msg_m1", blocks, T(1), usage=spent)
        sub._row("user", T(2), message={"role": "user", "content": [
            {"tool_use_id": "toolu_fork", "type": "tool_result", "content": "Fork started."},
            {"type": "text", "text": "You are the fork. Check the second half of the list."}]})
        sub.assistant("msg_f1", [tool_use("toolu_f1", "Bash", {"command": "tail -5 list.txt"})], T(3),
                      usage=usage(output=20))
        sub.result("toolu_f1", "five lines", T(4))
        sub.assistant("msg_f2", [text("Second half is fine.")], T(5), usage=usage(output=30))
        self.b.result("toolu_fork", "Fork started.", T(2), tool_use_result={"isAsync": True})
        if parallel:
            self.b.result("toolu_side", "a b", T(2))
        self.b.assistant("msg_m2", [text("Both halves are fine.")], T(9), usage=usage(output=10))
        return load(self.b.path)

    def test_a_fork_does_not_count_the_request_that_made_it_as_its_own(self):
        trace = self.fork()
        calls = [c for a in trace.actors.values() for c in a.calls]
        steps = [s for a in trace.actors.values() for s in a.steps]
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(steps), 2)
        self.assertEqual(sum(c.usage.output for c in calls), 260)
        self.assertEqual(sum(c.usage.cache_write_1h for c in calls), 50000)
        fork = trace.actors["a1"]
        self.assertEqual([(s.id, s.tool) for s in fork.steps], [("a1.01", "Bash")])
        self.assertEqual([c.id for c in fork.calls], ["msg_f1", "msg_f2"])

    def test_a_fork_is_linked_to_the_call_that_made_it(self):
        trace = self.fork()
        fork, made_by = trace.actors["a1"], trace.actors["main"].steps[0]
        self.assertEqual((fork.parent, fork.parent_step, made_by.child_actor), ("main", "m01", "a1"))
        self.assertEqual(fork.prompt, "Check the second half of the list.")
        self.assertEqual(fork.final_text, "Second half is fine.")
        self.assertEqual([s.turn for s in fork.steps], [0])
        self.assertEqual(trace.notes, [])

    def test_calls_made_beside_the_fork_stay_with_the_parent(self):
        trace = self.fork(parallel=True)
        self.assertEqual([(s.id, s.tool, s.ended is not None) for s in trace.actors["main"].steps],
                         [("m01", "Agent", True), ("m02", "Bash", True)])
        self.assertEqual([(s.id, s.tool, s.ended is not None) for s in trace.actors["a1"].steps],
                         [("a1.01", "Bash", True)])

    def test_a_subagent_result_saved_to_a_file_is_read_from_the_session_folder(self):
        self.dispatch(self.b, "toolu_1", 1)
        sub = self.b.subagent("abc", "kit:findings-browser", "toolu_1")
        sub.assistant("smsg_1", [tool_use("stoolu_1", "WebFetch", {"url": "https://example.test/doc"})], T(2))
        folder = self.b.path.with_suffix("") / "tool-results"
        folder.mkdir(parents=True)
        (folder / "stoolu_1.txt").write_text("THE WHOLE PAGE", encoding="utf-8")
        sub.result("stoolu_1", "<persisted-output>\nOutput too large (52.1KB). Full output saved to: %s\n\n"
                               "Preview (first 2KB):\nTHE\n</persisted-output>" % (folder / "stoolu_1.txt"), T(3))
        trace = load(self.b.path)
        self.assertEqual(trace.actors["a1"].steps[0].result_text, "THE WHOLE PAGE")

    def test_agent_numbers_follow_first_timestamp(self):
        self.dispatch(self.b, "toolu_1", 1)
        self.dispatch(self.b, "toolu_2", 2)
        self.work(self.b.subagent("aaa", "kit:late", "toolu_2"), 9, prefix="l")
        self.work(self.b.subagent("zzz", "kit:early", "toolu_1"), 5, prefix="e")
        trace = load(self.b.path)
        self.assertEqual(trace.actors["a1"].agent_id, "zzz")
        self.assertEqual(trace.actors["a2"].agent_id, "aaa")
        self.assertEqual([s.child_actor for s in trace.actors["main"].steps], ["a1", "a2"])

    def test_nested_subagent_links_to_its_parent_agent(self):
        self.dispatch(self.b, "toolu_1", 1)
        one = self.b.subagent("one", "kit:outer", "toolu_1")
        one.prompt("outer work", T(2), origin=None)
        self.dispatch(one, "ntoolu_1", 3, agent_type="kit:inner", prompt="inner work")
        self.work(self.b.subagent("two", "kit:inner", "ntoolu_1", spawnDepth=2), 4, prefix="inner_")
        trace = load(self.b.path)
        a1, a2 = trace.actors["a1"], trace.actors["a2"]
        self.assertEqual((a2.parent, a2.parent_step, a2.prompt), ("a1", "a1.01", "inner work"))
        self.assertEqual(a1.steps[0].child_actor, "a2")
        self.assertEqual((a1.parent, a1.parent_step), ("main", "m01"))

    def test_unlinked_subagent_is_kept_with_note(self):
        self.b.prompt("go", T(0))
        self.work(self.b.subagent("abc", "kit:lost", "toolu_missing"), 2)
        trace = load(self.b.path)
        a1 = trace.actors["a1"]
        self.assertIsNone(a1.parent)
        self.assertIsNone(a1.parent_step)
        self.assertTrue(any("no matching call" in n for n in trace.notes))
        self.assertEqual(a1.prompt, "List reachable findings for project X")
        self.assertEqual([s.turn for s in a1.steps], [-1, -1])

    def test_missing_subagent_dir_is_fine(self):
        self.b.prompt("go", T(0))
        self.dispatch(self.b, "toolu_1", 1)
        trace = load(self.b.path)
        self.assertEqual(list(trace.actors), ["main"])
        self.assertIsNone(trace.actors["main"].steps[0].child_actor)

    def test_unfinished_and_background(self):
        self.dispatch(self.b, "toolu_1", 1)
        self.b.result("toolu_1", "Async agent launched", T(1.5),
                      tool_use_result={"isAsync": True, "status": "async_launched", "agentId": "abc"})
        self.work(self.b.subagent("abc", "kit:x", "toolu_1", finished=False), 2)
        a1 = load(self.b.path).actors["a1"]
        self.assertFalse(a1.finished)
        self.assertTrue(a1.background)

    def test_background_is_also_read_from_the_meta_request_shape(self):
        self.dispatch(self.b, "toolu_1", 1)
        self.work(self.b.subagent("abc", "kit:x", "toolu_1", requestShape="background"), 2)
        self.assertTrue(load(self.b.path).actors["a1"].background)

    def test_transcript_without_meta_is_still_an_actor(self):
        sub = self.b.subagent("abc", "kit:x", "toolu_1")
        self.work(sub, 2)
        (sub.path.parent / "agent-abc.meta.json").unlink()
        a1 = load(self.b.path).actors["a1"]
        self.assertEqual((a1.name, a1.agent_id, a1.finished, len(a1.steps)), ("agent", "abc", None, 2))

    def test_unreadable_meta_is_treated_as_missing(self):
        sub = self.b.subagent("abc", "kit:x", "toolu_1")
        self.work(sub, 2)
        (sub.path.parent / "agent-abc.meta.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(load(self.b.path).actors["a1"].name, "agent")

    def test_session_span_covers_subagents_that_outlive_the_main_thread(self):
        self.b.prompt("go", T(0))
        self.dispatch(self.b, "toolu_1", 1)
        self.work(self.b.subagent("abc", "kit:x", "toolu_1"), 50)
        trace = load(self.b.path)
        self.assertEqual((trace.started, trace.ended), (parse_ts(T(0)), parse_ts(T(55))))

    def test_subagent_notes_and_api_errors_carry_the_actor_key(self):
        self.dispatch(self.b, "toolu_1", 1)
        sub = self.b.subagent("abc", "kit:x", "toolu_1")
        self.work(sub, 2)
        sub.raw_line("{broken")
        sub.assistant("smsg_err", [text("API Error: Connection lost")], T(9), model="<synthetic>",
                      isApiErrorMessage=True, error="server_error")
        trace = load(self.b.path)
        self.assertIn("a1: 1 unreadable line(s) skipped", trace.notes)
        self.assertEqual([(e["actor"], e["error"]) for e in trace.api_errors], [("a1", "server_error")])


if __name__ == "__main__":
    unittest.main()
