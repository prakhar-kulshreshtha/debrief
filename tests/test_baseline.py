import unittest

from debrief.baseline import apply, describe
from debrief.model import Actor, Step, Trace


def step(tool="Bash", input=None, **kw):
    kw.setdefault("ended", 2.0)
    return Step(id="m01", tool_use_id="toolu_1", actor="main", tool=tool, input=input or {}, started=1.0, **kw)


def applied(s, *more):
    main = Actor(key="main", kind="main", name="main", steps=[s])
    actors = {"main": main}
    for actor in more:
        actors[actor.key] = actor
    apply(Trace(harness="claude", session_id="sid", actors=actors))
    return s


class PurposeTest(unittest.TestCase):
    def test_recorded_description_wins(self):
        s = applied(step(input={"command": "ls"}, recorded_purpose="List files", said_before="Let me look."))
        self.assertEqual((s.purpose, s.purpose_source), ("List files", "recorded"))

    def test_last_sentence_said_before_the_call(self):
        s = applied(step(input={"command": "cat c"}, said_before="The build passed. Now I will check the config."))
        self.assertEqual((s.purpose, s.purpose_source), ("Now I will check the config.", "said"))

    def test_said_sentence_can_end_in_a_colon_or_a_line_break(self):
        s = applied(step(said_before="Tests are green.\n\nLet me look at the hook:"))
        self.assertEqual(s.purpose, "Let me look at the hook:")

    def test_said_sentence_is_capped_at_200_characters(self):
        s = applied(step(said_before="word " * 100))
        self.assertEqual(len(s.purpose), 200)
        self.assertTrue(s.purpose.endswith("…"))

    def test_template_when_nothing_was_recorded_or_said(self):
        s = applied(step(input={"command": "git status"}))
        self.assertEqual((s.purpose, s.purpose_source), ("git status", "inferred"))

    def test_existing_text_is_not_overwritten(self):
        s = step(input={"command": "ls"}, recorded_purpose="List files", result_text="a.txt",
                 purpose="Checked what the repo holds", purpose_source="model",
                 outcome="Two files", outcome_source="model")
        applied(s)
        self.assertEqual((s.purpose, s.purpose_source, s.outcome, s.outcome_source),
                         ("Checked what the repo holds", "model", "Two files", "model"))

    def test_purpose_and_outcome_are_filled_independently(self):
        s = applied(step(input={"command": "ls"}, result_text="a.txt", purpose="Given", purpose_source="model"))
        self.assertEqual((s.purpose_source, s.outcome, s.outcome_source), ("model", "a.txt", "inferred"))

    def test_every_actor_is_covered(self):
        inner = Step(id="a1.01", tool_use_id="t2", actor="a1", tool="Read", input={"file_path": "/x/y.py"})
        applied(step(), Actor(key="a1", kind="subagent", name="kit:x", steps=[inner]))
        self.assertEqual((inner.purpose, inner.purpose_source), ("Read y.py", "inferred"))


class DescribeTest(unittest.TestCase):
    def d(self, tool, **input):
        return describe(step(tool=tool, input=input))

    def test_file_tools_name_the_file(self):
        self.assertEqual(self.d("Read", file_path="/work/proj/src/app.py"), "Read app.py")
        self.assertEqual(self.d("Write", file_path="/work/proj/out.md", content="x"), "Write out.md")
        self.assertEqual(self.d("Edit", file_path="a/b.txt", old_string="x", new_string="y"), "Edit b.txt")
        self.assertEqual(self.d("NotebookEdit", notebook_path="/n/book.ipynb"), "NotebookEdit book.ipynb")
        self.assertEqual(self.d("Read"), "Read")

    def test_glob(self):
        self.assertEqual(self.d("Glob", pattern="**/*.py"), "Find files matching **/*.py")

    def test_grep_with_and_without_a_path(self):
        self.assertEqual(self.d("Grep", pattern="TODO"), 'Search for "TODO"')
        self.assertEqual(self.d("Grep", pattern="TODO", path="src"), 'Search for "TODO" in src')

    def test_bash_is_the_first_line_of_the_command(self):
        self.assertEqual(self.d("Bash", command="git status"), "git status")
        self.assertEqual(self.d("Bash", command="\ncd /tmp &&\n  ls -la"), "cd /tmp && …")
        long = self.d("Bash", command="x" * 500)
        self.assertEqual(len(long), 120)
        self.assertTrue(long.endswith("…"))

    def test_agent_and_task(self):
        self.assertEqual(self.d("Agent", subagent_type="kit:findings-browser", description="List findings", prompt="p"),
                         "Delegate to kit:findings-browser: List findings")
        self.assertEqual(self.d("Task", subagent_type="Explore"), "Delegate to Explore")
        self.assertEqual(self.d("Agent", description="Check it"), "Delegate to agent: Check it")

    def test_skill_toolsearch_webfetch_websearch(self):
        self.assertEqual(self.d("Skill", skill="superpowers:brainstorming"), "Load skill superpowers:brainstorming")
        self.assertEqual(self.d("ToolSearch", query="select:WebFetch"), "Look up tools: select:WebFetch")
        self.assertEqual(self.d("WebFetch", url="https://example.test/a", prompt="p"), "Fetch https://example.test/a")
        self.assertEqual(self.d("WebSearch", query="claude pricing"), "Search the web: claude pricing")

    def test_mcp_tool_names_tool_server_and_two_scalar_arguments(self):
        self.assertEqual(self.d("mcp__plugin_atlassian_atlassian__getJiraIssue", issueIdOrKey="QA-1"),
                         "getJiraIssue via plugin_atlassian_atlassian issueIdOrKey=QA-1")
        self.assertEqual(self.d("mcp__srv__do", a=1, nested={"k": 1}, b=True, c="third"), "do via srv a=1 b=true")
        self.assertEqual(self.d("mcp__srv__ping"), "ping via srv")

    def test_unknown_tool_shows_its_first_argument(self):
        self.assertEqual(self.d("TaskStop", task_id="t1", force=True), "TaskStop task_id=t1")
        self.assertEqual(self.d("Mystery"), "Mystery")
        self.assertEqual(self.d("Mystery", blob={"a": 1}), "Mystery")

    def test_long_argument_values_are_shortened(self):
        text = self.d("mcp__srv__do", q="y" * 300)
        self.assertLessEqual(len(text), 160)


class OutcomeTest(unittest.TestCase):
    def outcome(self, **kw):
        s = applied(step(**kw))
        self.assertEqual(s.outcome_source, "inferred")
        return s.outcome

    def test_blocked_by_permission(self):
        self.assertEqual(self.outcome(permission="reject", permission_reason="safetyCheck", is_error=True,
                                      result_text="denied"), "Blocked by permission check (safetyCheck)")
        self.assertEqual(self.outcome(permission="reject"), "Blocked by permission check")

    def test_error_shows_the_first_line(self):
        self.assertEqual(self.outcome(is_error=True, result_text="\nfatal: not a git repository\nmore"),
                         "Error: fatal: not a git repository")
        self.assertEqual(self.outcome(is_error=True, result_text="Error: Exit code 1\nboom"), "Error: Exit code 1")
        self.assertEqual(self.outcome(is_error=True, result_text="<tool_use_error>File not found</tool_use_error>"),
                         "Error: File not found")
        self.assertEqual(self.outcome(is_error=True), "Error (no message)")
        self.assertLessEqual(len(self.outcome(is_error=True, result_text="e" * 900)), 167)

    def test_interrupted(self):
        self.assertEqual(self.outcome(interrupted=True, result_text="partial"), "Interrupted")

    def test_no_result_recorded(self):
        self.assertEqual(self.outcome(ended=None), "No result recorded")

    def test_started_in_the_background(self):
        self.assertEqual(self.outcome(background=True, result_text="Command running in background with ID: b1"),
                         "Started in the background")

    def test_agent_step_reports_the_child_steps(self):
        child = Actor(key="a1", kind="subagent", name="kit:x", steps=[
            Step(id="a1.0%d" % n, tool_use_id="c%d" % n, actor="a1", tool="Bash", input={}) for n in (1, 2, 3)])
        s = applied(step(tool="Agent", child_actor="a1", result_text="Found 3."), child)
        self.assertEqual(s.outcome, "Returned after 3 steps")
        one = Actor(key="a1", kind="subagent", name="kit:x", steps=child.steps[:1])
        self.assertEqual(applied(step(tool="Agent", child_actor="a1", result_text="ok"), one).outcome,
                         "Returned after 1 step")

    def test_read_reports_the_lines_it_returned(self):
        read = dict(tool="Read", input={"file_path": "/a/b.py"})
        self.assertEqual(self.outcome(result_text="38\timport x\n39\t\n40\tprint(x)", **read), "Read 3 lines (38–40)")
        self.assertEqual(self.outcome(result_text="1\tonly\n\n<system-reminder>note</system-reminder>", **read),
                         "Read 1 line (1)")
        self.assertEqual(self.outcome(result_text="38\tx\n… [900 characters omitted] …\n80\ty", result_truncated=True,
                                      **read), "Read from line 38 (long result, shortened here)")
        self.assertEqual(self.outcome(result_text="[image]", **read), "[image]")

    def test_edit_and_write_name_the_file(self):
        self.assertEqual(self.outcome(tool="Edit", input={"file_path": "/a/b.py"},
                                      result_text="The file /a/b.py has been updated successfully."), "Edited b.py")
        self.assertEqual(self.outcome(tool="Write", input={"file_path": "/a/c.md"},
                                      result_text="File created successfully at: /a/c.md"), "Wrote c.md")
        self.assertEqual(self.outcome(tool="Write", input={"file_path": "/a/c.md"},
                                      result_text="The file /a/c.md has been updated successfully."), "Wrote c.md")
        self.assertEqual(self.outcome(tool="Edit", input={"file_path": "/a/b.py"}, result_text="Something else"),
                         "Something else")

    def test_no_output(self):
        self.assertEqual(self.outcome(result_text="  \n"), "No output")

    def test_lines_with_no_words_are_passed_over(self):
        self.assertEqual(self.outcome(result_text="---\nagent:\n  name: x"), "agent: (+2 more lines)")
        self.assertEqual(self.outcome(result_text='{\n  "count": 146\n}'), '"count": 146 (+2 more lines)')
        self.assertEqual(self.outcome(result_text="---\n==="), "--- (+1 more line)")

    def test_output_saved_to_a_file_reads_past_the_wrapper(self):
        wrapped = ("<persisted-output>\nOutput too large (52.1KB). Full output saved to: /home/u/s/tool-results/t.txt\n\n"
                   "Preview (first 2KB):\n---\nagent:\n</persisted-output>")
        self.assertEqual(self.outcome(result_text=wrapped), "Output too large (52.1KB), only a preview was kept")

    def test_first_line_and_how_many_more(self):
        self.assertEqual(self.outcome(result_text="a.txt\nb.txt\n\nc.txt\n"), "a.txt (+2 more lines)")
        self.assertEqual(self.outcome(result_text="only"), "only")
        self.assertEqual(self.outcome(result_text="one\ntwo"), "one (+1 more line)")
        long = self.outcome(result_text="z" * 500)
        self.assertEqual(len(long), 120)


if __name__ == "__main__":
    unittest.main()
