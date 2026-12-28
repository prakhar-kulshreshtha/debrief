import json
import json
import tempfile
import unittest
from pathlib import Path

from debrief.adapters.claude import RESULT_CAP, SAID_CAP, load
from debrief.model import Usage, parse_ts
from tests.helpers import SESSION_ID, T, TranscriptBuilder, text, thinking, tool_use, usage


class Base(unittest.TestCase):
    builder_args = {}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.b = TranscriptBuilder(Path(self.tmp.name), **self.builder_args)

    def load(self):
        trace = load(self.b.path)
        return trace, trace.actors["main"]

    def call(self, n, sec, tool="Bash", input=None, said=None, result="ok", result_sec=None, **result_kw):
        """One message holding one tool call, and its result unless result is None."""
        blocks = ([text(said)] if said else []) + [tool_use("toolu_%d" % n, tool, input or {"command": "ls"})]
        self.b.assistant("msg_%d" % n, blocks, T(sec))
        if result is not None:
            self.b.result("toolu_%d" % n, result, T(sec + 1 if result_sec is None else result_sec), **result_kw)


class UsageTest(Base):
    def test_tokens_counted_once_per_message_id(self):
        self.b.assistant(
            "msg_1",
            [thinking("hm"), text("Looking."), tool_use("toolu_1", "Bash", {"command": "ls"})],
            T(1), usage=usage(input=10, output=20, w1h=30, read=40),
        )
        _, main = self.load()
        self.assertEqual(len(main.calls), 1)
        self.assertEqual(main.calls[0].usage, Usage(input=10, output=20, cache_write_1h=30, cache_read=40))
        self.assertEqual((main.calls[0].model, main.calls[0].stop_reason), ("claude-opus-5-6", "tool_use"))
        self.assertEqual(main.models, ["claude-opus-5-6"])

    def test_cache_creation_without_breakdown_counts_as_5m(self):
        self.b.assistant("msg_1", [text("hi")], T(1),
                         usage={"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 50})
        _, main = self.load()
        self.assertEqual(main.calls[0].usage.cache_write_5m, 50)
        self.assertEqual(main.calls[0].usage.cache_write_1h, 0)

    def test_speed_tier_geo_and_web_search_are_read(self):
        self.b.assistant("msg_1", [text("hi")], T(1),
                         usage=usage(web_search=2, speed="fast", service_tier="batch", inference_geo="us"))
        _, main = self.load()
        call = main.calls[0]
        self.assertEqual((call.speed, call.service_tier, call.inference_geo, call.usage.web_search),
                         ("fast", "batch", "us", 2))

    def test_assistant_row_without_usage(self):
        self.b.assistant("msg_1", [text("hi")], T(1), usage=None)
        _, main = self.load()
        self.assertEqual(main.calls[0].usage, Usage())

    def test_synthetic_api_error_is_not_an_api_call(self):
        self.b.assistant("msg_1", [text("Working.")], T(1), usage=usage(output=5))
        self.b.assistant("msg_err", [text("Not logged in · Please run /login")], T(3), model="<synthetic>",
                         isApiErrorMessage=True, error="authentication_failed")
        trace, main = self.load()
        self.assertEqual([c.id for c in main.calls], ["msg_1"])
        self.assertEqual(main.models, ["claude-opus-5-6"])
        self.assertEqual(trace.api_errors, [{
            "ts": parse_ts(T(3)), "actor": "main", "error": "authentication_failed",
            "text": "Not logged in · Please run /login"}])
        self.assertEqual(trace.final_answer, "Working.", "the harness wrote the error, the model did not")

    def test_an_api_error_message_is_not_something_the_model_said(self):
        self.b.prompt("go", T(0))
        self.b.assistant("msg_1", [text("I will list the files.")], T(1), usage=usage(output=5))
        self.b.assistant("msg_err", [text("API Error: Connection lost mid-response")], T(2), model="<synthetic>",
                         isApiErrorMessage=True, error="server_error")
        self.b.assistant("msg_2", [tool_use("toolu_1", "Bash", {"command": "ls"})], T(3))
        self.b.result("toolu_1", "a.txt", T(4))
        trace, main = self.load()
        self.assertEqual(main.steps[0].said_before, "I will list the files.")
        self.assertEqual(trace.final_answer, "I will list the files.")
        self.assertEqual(len(trace.api_errors), 1)


class StepTest(Base):
    def test_steps_in_order_with_ids_purpose_and_said_before(self):
        self.b.prompt("look", T(0))
        self.b.assistant("msg_1", [text("Let me look around."),
                                   tool_use("toolu_1", "Bash", {"command": "ls", "description": "List files"})], T(1))
        self.b.result("toolu_1", "a.txt\nb.txt", T(2))
        self.b.assistant("msg_2", [tool_use("toolu_2", "Read", {"file_path": "/work/proj/a.txt"})], T(3))
        self.b.result("toolu_2", "hello", T(4))
        _, main = self.load()
        self.assertEqual([s.id for s in main.steps], ["m01", "m02"])
        self.assertEqual([(s.tool, s.tool_use_id, s.actor) for s in main.steps],
                         [("Bash", "toolu_1", "main"), ("Read", "toolu_2", "main")])
        self.assertEqual(main.steps[0].recorded_purpose, "List files")
        self.assertEqual(main.steps[0].said_before, "Let me look around.")
        self.assertEqual(main.steps[0].result_text, "a.txt\nb.txt")
        self.assertEqual(main.steps[0].input, {"command": "ls", "description": "List files"})
        self.assertEqual((main.steps[1].recorded_purpose, main.steps[1].said_before), ("", ""))

    def test_parallel_calls_in_one_message_share_said_before(self):
        self.b.assistant("msg_1", [text("Checking both."), tool_use("toolu_1", "Read", {"file_path": "a"}),
                                   tool_use("toolu_2", "Read", {"file_path": "b"})], T(1))
        self.b.assistant("msg_2", [tool_use("toolu_3", "Read", {"file_path": "c"})], T(2))
        _, main = self.load()
        self.assertEqual([s.said_before for s in main.steps], ["Checking both.", "Checking both.", ""])

    def test_said_before_keeps_the_tail_when_long(self):
        self.call(1, 1, said="x" * 2000 + " THE END.")
        _, main = self.load()
        self.assertLessEqual(len(main.steps[0].said_before), SAID_CAP + 1)
        self.assertTrue(main.steps[0].said_before.endswith("THE END."))

    def test_timing_prefers_call_started_then_falls_back(self):
        self.b.assistant("msg_1", [tool_use("toolu_1", "Bash", {"command": "ls"})], T(1))
        self.b.call_started("toolu_1", "Bash", T(2))
        self.b.result("toolu_1", "ok", T(5))
        self.b.assistant("msg_2", [tool_use("toolu_2", "Bash", {"command": "ls"})], T(6))
        self.b.result("toolu_2", "ok", T(7))
        _, main = self.load()
        t0 = parse_ts(T(0))
        s1, s2 = main.steps
        self.assertAlmostEqual(s1.started - t0, 2.0)
        self.assertAlmostEqual(s1.duration, 3.0)
        self.assertAlmostEqual(s2.started - t0, 6.0)
        self.assertAlmostEqual(s2.duration, 1.0)

    def test_error_and_rejected_permission(self):
        self.call(1, 1, result="Permission denied by safety check", is_error=True,
                  decision="reject", reason="safetyCheck")
        _, main = self.load()
        step = main.steps[0]
        self.assertTrue(step.is_error)
        self.assertEqual((step.permission, step.permission_reason), ("reject", "safetyCheck"))

    def test_accepted_permission_is_recorded(self):
        self.call(1, 1, reason="classifier")
        _, main = self.load()
        self.assertEqual((main.steps[0].permission, main.steps[0].permission_reason, main.steps[0].is_error),
                         ("accept", "classifier", False))

    def test_result_content_blocks_and_images(self):
        self.call(1, 1, result=[{"type": "text", "text": "a"},
                                {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                                {"type": "tool_reference", "tool_name": "Grep"}])
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "a\n[image]\n[tool reference: Grep]")

    def test_long_result_is_capped_with_original_size(self):
        self.call(1, 1, result="A" * 30000 + "B" * 20000)
        _, main = self.load()
        step = main.steps[0]
        self.assertLess(len(step.result_text), 17000)
        self.assertGreater(len(step.result_text), RESULT_CAP)
        self.assertEqual(step.result_bytes, 50000)
        self.assertTrue(step.result_truncated)
        self.assertIn("[34000 characters omitted]", step.result_text)
        self.assertTrue(step.result_text.startswith("AAAA") and step.result_text.endswith("BBBB"))

    def test_short_result_is_kept_whole_and_sized_in_utf8_bytes(self):
        self.call(1, 1, result="é" * 10)
        _, main = self.load()
        self.assertEqual((main.steps[0].result_text, main.steps[0].result_bytes, main.steps[0].result_truncated),
                         ("é" * 10, 20, False))

    def persisted(self, name="out-1.txt"):
        folder = self.b.path.with_suffix("") / "tool-results"
        folder.mkdir(parents=True)
        (folder / name).write_text("FULL OUTPUT FROM FILE", encoding="utf-8")
        return folder / name

    def test_persisted_output_is_read_from_file(self):
        path = self.persisted()
        self.call(1, 1, result="<persisted-output>preview</persisted-output>",
                  tool_use_result={"stdout": "", "persistedOutputPath": str(path), "persistedOutputSize": 21})
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "FULL OUTPUT FROM FILE")
        self.assertEqual(main.steps[0].result_bytes, 21)

    def test_persisted_output_is_found_after_the_session_folder_moved(self):
        self.persisted()
        self.call(1, 1, result="preview",
                  tool_use_result={"persistedOutputPath": "/old/home/%s/tool-results/out-1.txt" % SESSION_ID})
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "FULL OUTPUT FROM FILE")

    WRAPPED = ("<persisted-output>\nOutput too large (52.1KB). Full output saved to: %s\n\n"
               "Preview (first 2KB):\nabc\n</persisted-output>")

    def test_persisted_output_named_only_in_the_text_is_read_from_file(self):
        # Sub-agent rows carry no persistedOutputPath: the file is named in the text alone.
        self.persisted("out-9.txt")
        self.call(1, 1, result=self.WRAPPED % ("/old/home/%s/tool-results/out-9.txt" % SESSION_ID))
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "FULL OUTPUT FROM FILE")
        self.assertEqual(main.steps[0].result_bytes, 21)

    def test_persisted_output_is_found_by_the_call_id_when_the_text_names_no_file(self):
        self.persisted("toolu_1.txt")
        self.call(1, 1, result="<persisted-output>\nOutput too large.\nPreview:\nabc\n</persisted-output>")
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "FULL OUTPUT FROM FILE")

    def test_a_file_named_in_the_text_outside_the_session_folder_is_never_read(self):
        outside = Path(self.tmp.name) / "private.txt"
        outside.write_text("NOT FOR THE REPORT", encoding="utf-8")
        wrapped = self.WRAPPED % outside
        self.call(1, 1, result=wrapped)
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, wrapped)

    def test_ordinary_output_is_never_swapped_for_a_file_with_the_call_id(self):
        self.persisted("toolu_1.txt")
        self.call(1, 1, result="plain output")
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "plain output")

    def test_persisted_path_outside_the_session_folder_is_never_read(self):
        outside = Path(self.tmp.name) / "private.txt"
        outside.write_text("NOT FOR THE REPORT", encoding="utf-8")
        self.call(1, 1, result="preview", tool_use_result={"persistedOutputPath": str(outside)})
        _, main = self.load()
        self.assertEqual(main.steps[0].result_text, "preview")

    def test_background_and_interrupted_flags(self):
        self.call(1, 1, tool_use_result={"stdout": "", "backgroundTaskId": "b1"})
        self.call(2, 3, tool="Agent", input={"subagent_type": "x", "prompt": "p"},
                  tool_use_result={"isAsync": True, "status": "async_launched", "agentId": "abc"})
        self.call(3, 5, tool_use_result={"stdout": "", "interrupted": True})
        self.call(4, 7, tool_use_result=["a", "list"])
        self.call(5, 9, tool_use_result="a string")
        _, main = self.load()
        self.assertEqual([s.background for s in main.steps], [True, True, False, False, False])
        self.assertEqual([s.interrupted for s in main.steps], [False, False, True, False, False])

    def test_tool_call_without_result_marks_open_step(self):
        self.call(1, 1)
        self.call(2, 3, result=None)
        _, main = self.load()
        self.assertIsNone(main.steps[-1].ended)
        self.assertIsNone(main.steps[-1].duration)
        self.assertEqual(main.steps[-1].result_text, "")

    def test_result_without_matching_call_is_noted(self):
        self.b.result("toolu_gone", "x", T(1))
        trace, main = self.load()
        self.assertEqual(main.steps, [])
        self.assertIn("1 result(s) without a matching call", trace.notes)


class TurnTest(Base):
    COMMAND = ("<command-name>/model</command-name>\n            <command-message>model</command-message>\n"
               "            <command-args>opus</command-args>")
    NOTIFICATION = ("<task-notification>\n<task-id>t1</task-id>\n<status>completed</status>\n"
                    "<summary>Background command \"sleep\" completed</summary>\n</task-notification>")

    def test_turns_from_prompts_commands_and_notifications(self):
        self.b.prompt("do it", T(0))
        self.call(1, 1)
        self.call(2, 3)
        self.b.prompt(self.COMMAND, T(5), origin=None)
        self.b.prompt("<local-command-stdout>Set model to opus</local-command-stdout>", T(5.1), origin=None)
        self.b.prompt(self.NOTIFICATION, T(6), origin="task-notification")
        self.call(3, 7)
        trace, main = self.load()
        self.assertEqual([t.kind for t in trace.turns], ["prompt", "command", "notification"])
        self.assertEqual([t.index for t in trace.turns], [0, 1, 2])
        self.assertEqual(trace.turns[1].prompt, "/model opus")
        self.assertEqual(trace.turns[2].prompt, 'Background command "sleep" completed')
        self.assertEqual([s.turn for s in main.steps], [0, 0, 2])
        self.assertEqual(trace.turns[0].ts, parse_ts(T(0)))

    def test_old_transcript_without_origin_uses_text_rules(self):
        self.b.prompt("<system-reminder>\nnoise\n</system-reminder>", T(0), origin=None)
        self.b.prompt("do the thing", T(1), origin=None)
        trace, _ = self.load()
        self.assertEqual([t.prompt for t in trace.turns], ["do the thing"])

    def test_bash_input_is_a_bash_turn_and_its_output_rows_are_skipped(self):
        self.b.prompt("<bash-input>git status</bash-input>", T(0), origin=None)
        self.b.prompt("<bash-stdout>clean</bash-stdout><bash-stderr></bash-stderr>", T(0.1), origin=None)
        self.b.prompt("<local-command-caveat>Caveat</local-command-caveat>", T(0.2), origin=None, isMeta=True)
        self.b.prompt("plain meta text", T(0.3), origin=None, isMeta=True)
        self.b.prompt("<bash-input>ls</bash-input>", T(1))
        trace, _ = self.load()
        self.assertEqual([(t.kind, t.prompt) for t in trace.turns], [("bash", "git status"), ("bash", "ls")])

    def test_headless_prompt_and_typed_skill_command_are_prompts(self):
        skill = ("<command-message>debrief:debrief</command-message>\n<command-name>/debrief:debrief</command-name>\n"
                 "<command-args>use the x agent to check</command-args>")
        self.b.prompt(skill, T(0), origin=None, promptSource="sdk", turnOrigin="sdk")
        self.b.prompt(skill, T(1))
        self.b.prompt("just text", T(2), origin=None, promptSource="sdk", turnOrigin="sdk")
        trace, _ = self.load()
        self.assertEqual([(t.kind, t.prompt) for t in trace.turns], [
            ("prompt", "/debrief:debrief use the x agent to check"),
            ("prompt", "/debrief:debrief use the x agent to check"),
            ("prompt", "just text")])

    def test_compaction_summary_is_not_a_turn(self):
        self.b.prompt("real", T(0))
        self.b.prompt("This session is being continued from a previous conversation.", T(5), origin=None,
                      isCompactSummary=True, isVisibleInTranscriptOnly=True)
        trace, _ = self.load()
        self.assertEqual([t.prompt for t in trace.turns], ["real"])

    def test_peer_message_is_a_peer_turn(self):
        self.b.prompt('Another Claude session sent a message:\n<agent-message from="abc">report</agent-message>',
                      T(3), origin="peer")
        trace, _ = self.load()
        self.assertEqual([t.kind for t in trace.turns], ["peer"])

    def test_prompt_made_of_content_blocks(self):
        self.b.prompt([{"type": "text", "text": "look at this"},
                       {"type": "image", "source": {"type": "base64", "data": "AAAA"}}], T(0))
        trace, _ = self.load()
        self.assertEqual([(t.kind, t.prompt) for t in trace.turns], [("prompt", "look at this\n[image]")])

    def test_steps_before_any_prompt_get_turn_minus_one(self):
        self.call(1, 1)
        self.b.prompt("now this", T(3))
        self.call(2, 4)
        _, main = self.load()
        self.assertEqual([s.turn for s in main.steps], [-1, 0])

    def test_turn_duration_and_compaction(self):
        self.b.prompt("go", T(0))
        self.b.system("turn_duration", T(5), durationMs=142439, messageCount=3)
        self.b.system("compact_boundary", T(6), content="Conversation compacted",
                      compactMetadata={"trigger": "auto", "preTokens": 369953, "postTokens": 22013})
        self.b.system("stop_hook_summary", T(7), hookCount=1)
        trace, _ = self.load()
        self.assertEqual(trace.turns[0].duration_ms, 142439)
        self.assertEqual(trace.compactions, [
            {"ts": parse_ts(T(6)), "trigger": "auto", "pre_tokens": 369953, "post_tokens": 22013}])


class SessionTest(Base):
    builder_args = {"entrypoint": "sdk-cli"}

    def test_session_fields_title_and_times(self):
        self.b.raw({"type": "custom-title", "customTitle": "My custom title", "sessionId": SESSION_ID})
        self.b.raw({"type": "ai-title", "aiTitle": "AI title", "sessionId": SESSION_ID})
        self.b.prompt("first prompt", T(0))
        self.b.assistant("msg_1", [text("done")], T(9))
        trace, main = self.load()
        self.assertEqual(trace.title, "My custom title")
        self.assertEqual((trace.cwd, trace.git_branch, trace.entrypoint), ("/work/proj", "main", "sdk-cli"))
        self.assertEqual((trace.harness, trace.session_id, trace.version), ("claude", SESSION_ID, "2.1.358"))
        self.assertEqual((trace.started, trace.ended), (parse_ts(T(0)), parse_ts(T(9))))
        self.assertEqual((main.started, main.ended), (parse_ts(T(0)), parse_ts(T(9))))
        self.assertEqual(trace.source_path, str(self.b.path))
        self.assertEqual((main.key, main.kind, main.name), ("main", "main", "main"))

    def test_title_falls_back_to_ai_title(self):
        self.b.raw({"type": "ai-title", "aiTitle": "AI title", "sessionId": SESSION_ID})
        self.b.prompt("first prompt", T(0))
        self.assertEqual(self.load()[0].title, "AI title")

    def test_title_falls_back_to_the_first_prompt(self):
        self.b.prompt(TurnTest.COMMAND, T(0), origin=None)
        self.b.prompt("word " * 40, T(1))
        title = self.load()[0].title
        self.assertEqual(len(title), 80)
        self.assertTrue(title.startswith("word word"))

    def test_final_answer_is_last_assistant_text(self):
        self.b.assistant("msg_1", [text("First.")], T(1))
        self.call(2, 2)
        self.b.assistant("msg_3", [text("All done.\n")], T(4))
        self.b.assistant("msg_4", [text("   ")], T(5))
        trace, main = self.load()
        self.assertEqual(trace.final_answer, "All done.")
        self.assertEqual(main.final_text, "All done.")

    def test_partial_last_line_and_unknown_records_do_not_crash(self):
        self.b.prompt("go", T(0))
        self.b.raw({"type": "brand-new-record", "x": 1})
        self.b.raw({"type": "assistant", "message": "not an object", "timestamp": T(1)})
        self.b.raw({"type": "user", "timestamp": T(2)})
        self.b.raw_line('{"type":"assistant","message":{"id":"msg_9","con')
        trace, main = self.load()
        self.assertIn("1 unreadable line(s) skipped", trace.notes)
        self.assertEqual((len(trace.turns), main.steps, main.calls), (1, [], []))

    def test_a_transcript_that_stops_mid_line_is_marked_as_cut_off(self):
        self.b.prompt("go", T(0))
        self.b.assistant("msg_1", [text("Working on it.")], T(1))
        self.assertFalse(load(self.b.path).truncated)
        self.b.raw_line('{"type":"assistant","message":{"id":"msg_2","content":[{"type":"te')
        trace = load(self.b.path)
        self.assertTrue(trace.truncated)
        self.assertEqual(trace.notes, ["1 unreadable line(s) skipped"])

    def test_a_bad_line_in_the_middle_is_not_a_cut_off_transcript(self):
        self.b.prompt("go", T(0))
        self.b.raw_line("{not json")
        self.b.assistant("msg_1", [text("Done.")], T(1))
        trace = load(self.b.path)
        self.assertFalse(trace.truncated)
        self.assertEqual(trace.final_answer, "Done.")

    def test_rows_that_make_no_sense_are_skipped_and_counted(self):
        self.b.prompt("go", T(0))
        self.b.prompt("odd origin", T(1), origin={"kind": ["human"]})
        self.b.prompt("odder origin", T(2), origin={"kind": {"a": 1}})
        self.b.raw_line('{"type":"assistant","timestamp":"%s","message":{"id":"msg_big","model":"m","content":[],'
                        '"usage":{"input_tokens":1e400,"output_tokens":NaN}}}' % T(3))
        self.b.raw_line('{"type":"cost-state","totalCostUSD":1e400,"totalAPIDuration":1e999}')
        self.b.raw_line('{"type":"user","timestamp":"9999-12-31T23:59:59.999Z","message":{"role":"user","content":"late"}}')
        self.b.raw_line('{"type":"user","timestamp":"0000-00-00T00:00:00Z","message":{"role":"user","content":"early"}}')
        self.b.raw_line("[" * 100000 + "]" * 100000)
        self.b.raw_line('{"type":"user","message":{"role":"user","content":' + "[" * 100000 + "]" * 100000 + "}}")
        self.b.assistant("msg_1", [tool_use("toolu_1", "Bash", {"command": "ls"})], T(4), usage=usage(output=7))
        self.b.result("toolu_1", "ok", T(5))
        self.b.assistant("msg_2", [text("Done.")], T(6), usage=usage(output=3))
        trace = load(self.b.path)
        main = trace.actors["main"]
        self.assertEqual(trace.final_answer, "Done.")
        self.assertEqual([s.id for s in main.steps], ["m01"])
        self.assertEqual(sum(c.usage.output for c in main.calls), 10)
        self.assertIsNone(trace.harness_cost)
        self.assertFalse(trace.truncated)
        self.assertTrue(any("skipped" in note for note in trace.notes), trace.notes)
        json.dumps(trace.to_dict(), allow_nan=False)  # nothing that is not a number got through

    def test_what_was_said_before_an_earlier_prompt_is_not_the_reason_for_a_later_call(self):
        self.b.prompt("what is six times seven?", T(0))
        self.b.assistant("msg_1", [text("The answer is 42.")], T(1))
        self.b.prompt("now list the files", T(60))
        self.b.assistant("msg_2", [tool_use("toolu_1", "Bash", {"command": "ls"})], T(61))
        self.b.result("toolu_1", "a b", T(62))
        self.b.assistant("msg_3", [text("Let me look closer."), tool_use("toolu_2", "Bash", {"command": "ls -la"})], T(63))
        steps = load(self.b.path).actors["main"].steps
        self.assertEqual([s.said_before for s in steps], ["", "Let me look closer."])

    def test_said_before_never_starts_in_the_middle_of_a_word(self):
        key = "k" * 42
        long = "word " * 200 + key + " " + "tail " * 113 + "end."
        self.assertTrue(long.index(key) < len(long) - 600 < long.index(key) + len(key), "the cut falls inside the word")
        self.b.prompt("go", T(0))
        self.b.assistant("msg_1", [text(long), tool_use("toolu_1", "Bash", {"command": "ls"})], T(1))
        said = load(self.b.path).actors["main"].steps[0].said_before
        self.assertTrue(said.startswith("…tail tail "), said[:40])
        self.assertNotIn("k", said)
        self.assertLessEqual(len(said), 601)

    def test_empty_transcript_gives_an_empty_trace(self):
        trace, main = self.load()
        self.assertEqual((trace.started, trace.ended, trace.turns, main.steps, trace.notes), (None, None, [], [], []))

    def test_session_owner_ids_never_reach_the_trace(self):
        self.b.raw({"type": "session-owner", "accountUuid": "ACC-SECRET", "organizationUuid": "ORG-SECRET",
                    "sessionId": SESSION_ID})
        self.b.prompt("go", T(0))
        trace, _ = self.load()
        dumped = json.dumps(trace.to_dict())
        self.assertNotIn("ACC-SECRET", dumped)
        self.assertNotIn("ORG-SECRET", dumped)

    def cost_state(self, total, **extra):
        row = {"type": "cost-state", "sessionId": SESSION_ID, "totalCostUSD": total, "totalAPIDuration": 243638,
               "totalToolDuration": 13682, "hasUnknownModelCost": False,
               "modelUsage": {"claude-opus-5-6": {
                   "inputTokens": 52, "outputTokens": 38418, "cacheReadInputTokens": 2050012,
                   "cacheCreationInputTokens": 154217, "cacheCreationEphemeral5mInputTokens": 154217,
                   "cacheCreationEphemeral1hInputTokens": 0, "webSearchRequests": 0, "costUSD": total}}}
        row.update(extra)
        self.b.raw(row)

    def test_harness_cost_takes_the_largest_recorded_total(self):
        self.cost_state(0.5)
        self.cost_state(0.97)
        self.cost_state(0.9)
        trace, _ = self.load()
        self.assertEqual(trace.harness_cost, {
            "total_usd": 0.97, "unknown_model_cost": False, "api_ms": 243638, "tool_ms": 13682,
            "models": {"claude-opus-5-6": {
                "input": 52, "output": 38418, "cache_read": 2050012, "cache_write_5m": 154217,
                "cache_write_1h": 0, "web_search": 0, "cost_usd": 0.97}}})

    def test_no_cost_state_row_means_no_harness_cost(self):
        self.b.prompt("go", T(0))
        self.assertIsNone(self.load()[0].harness_cost)

    def test_agent_setting_names_the_main_agent(self):
        self.b.raw({"type": "agent-setting", "agentSetting": "kit:pentest", "sessionId": SESSION_ID})
        self.assertEqual(self.load()[0].main_agent, "kit:pentest")


if __name__ == "__main__":
    unittest.main()
