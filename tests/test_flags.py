import unittest

from debrief.flags import (MUTATING_MCP_VERB, SHELL_WRITES, VALUE_OPTIONS, WRITE_TOOLS, Signals, Verdict, collect,
                           ending, final_failure, is_write, repeat_key, verdict)
from debrief.model import Actor, ApiCall, Step, Trace, Turn, Usage


def step(n, tool="Bash", input=None, actor="main", **kw):
    kw.setdefault("ended", 2.0)
    prefix = "m" if actor == "main" else actor + "."
    return Step(id="%s%02d" % (prefix, n), tool_use_id="toolu_%s_%d" % (actor, n), actor=actor, tool=tool,
                input=input if input is not None else {"command": "ls"}, started=1.0, **kw)


def bash(n, command, **kw):
    return step(n, "Bash", {"command": command}, **kw)


def trace(steps, prompt="do the thing", **kw):
    main = Actor(key="main", kind="main", name="main", steps=list(steps))
    return Trace(harness="claude", session_id="sid", turns=[Turn(0, prompt, "prompt", 0.0)],
                 actors={"main": main}, **kw)


class CountsTest(unittest.TestCase):
    def test_errors_and_denials(self):
        s = collect(trace([bash(1, "ls", is_error=True), bash(2, "rm -rf /", is_error=True, permission="reject"),
                           bash(3, "ls")]))
        self.assertEqual((s.tool_errors, s.denials), (2, 1))

    def test_errors_are_counted_in_every_actor(self):
        t = trace([bash(1, "ls", is_error=True)])
        t.actors["a1"] = Actor(key="a1", kind="subagent", name="kit:x", finished=True,
                               steps=[bash(1, "ls", actor="a1", is_error=True, permission="reject")])
        s = collect(t)
        self.assertEqual((s.tool_errors, s.denials), (2, 1))

    def test_unfinished_agents_and_compactions(self):
        t = trace([bash(1, "ls")], compactions=[{"ts": 1.0}, {"ts": 2.0}])
        t.actors["a1"] = Actor(key="a1", kind="subagent", name="kit:x", finished=False)
        t.actors["a2"] = Actor(key="a2", kind="subagent", name="kit:y", finished=True)
        t.actors["a3"] = Actor(key="a3", kind="subagent", name="kit:z", finished=None)
        s = collect(t)
        self.assertEqual((s.unfinished_agents, s.compactions), (1, 2))

    def test_self_reported_comes_from_narration(self):
        self.assertIsNone(collect(trace([])).self_reported)
        told = trace([], narration={"v": 1, "outcome": {"status": "partial", "why": "ran out of time"}})
        self.assertEqual(collect(told).self_reported, "partial")
        self.assertIsNone(collect(trace([], narration={"v": 1, "outcome": "odd"})).self_reported)

    def test_api_errors_are_counted(self):
        t = trace([bash(1, "ls")], api_errors=[{"ts": 0.5, "actor": "main", "error": "server_error", "text": "x"}])
        self.assertEqual(collect(t).api_errors, 1)


def said(n, ts, stop_reason="end_turn"):
    return ApiCall("msg_%d" % n, "m-test", ts, Usage(output=5), stop_reason=stop_reason)


def ran(steps, calls, turns=((0.0, "do the thing"),), **kw):
    """A main thread with its model requests, as the adapter builds it."""
    main = Actor(key="main", kind="main", name="main", steps=list(steps), calls=list(calls))
    asked = [Turn(i, text, "prompt", ts) for i, (ts, text) in enumerate(turns)]
    return Trace(harness="claude", session_id="sid", turns=asked, actors={"main": main}, **kw)


class EndedTest(unittest.TestCase):
    def test_closed_last_call_means_ended_normally(self):
        s = collect(trace([bash(1, "ls")]))
        self.assertEqual((s.ended_normally, s.ending), (True, ""))
        nothing_asked = Trace(harness="claude", session_id="sid", actors={"main": Actor("main", "main", "main")})
        self.assertTrue(collect(nothing_asked).ended_normally)
        self.assertTrue(collect(Trace(harness="claude", session_id="sid")).ended_normally)

    def test_an_answer_as_the_last_thing_is_a_normal_end(self):
        t = ran([bash(1, "ls")], [said(1, 1.0, "tool_use"), said(2, 3.0, "end_turn")])
        self.assertEqual((collect(t).ended_normally, ending(t)), (True, ""))

    def test_stopping_after_a_tool_result_is_not_a_normal_end(self):
        t = ran([bash(1, "ls")], [said(1, 1.0, "tool_use")])
        s = collect(t)
        self.assertFalse(s.ended_normally)
        self.assertEqual(s.ending, "it stopped after a tool result, before the model went on")

    def test_stopping_with_a_call_still_running_says_so(self):
        t = ran([bash(1, "sleep 999", ended=None)], [said(1, 1.0, "tool_use")])
        self.assertEqual(collect(t).ending, "it stopped with a tool call still running")

    def test_a_last_prompt_nobody_answered_is_not_a_normal_end(self):
        t = ran([bash(1, "ls")], [said(1, 1.0, "tool_use"), said(2, 3.0)], turns=[(0.0, "first"), (60.0, "and now this")])
        s = collect(t)
        self.assertEqual((s.ended_normally, s.ending), (False, "the last prompt was never answered"))
        self.assertFalse(collect(trace([])).ended_normally, "asked, and nothing at all came back")

    def test_an_interrupt_as_the_last_thing_is_called_that(self):
        t = ran([bash(1, "ls")], [said(1, 1.0, "tool_use")],
                turns=[(0.0, "first"), (60.0, "[Request interrupted by user for tool use]")])
        self.assertEqual(collect(t).ending, "the user interrupted it")

    def test_a_reply_cut_off_at_the_output_limit_is_not_a_normal_end(self):
        t = ran([], [said(1, 1.0, "max_tokens")])
        self.assertEqual(collect(t).ending, "the last reply was cut off at the output limit")

    def test_a_transcript_that_stops_mid_line_is_not_a_normal_end(self):
        t = ran([], [said(1, 1.0)], truncated=True)
        self.assertEqual(collect(t).ending, "the transcript stops in the middle of a line")

    def test_an_earlier_call_left_open_does_not_undo_a_later_answer(self):
        t = ran([bash(1, "sleep 999", ended=None)], [said(1, 1.0, "tool_use"), said(2, 90.0, "end_turn")],
                turns=[(0.0, "first"), (80.0, "never mind, just summarise")])
        self.assertEqual((collect(t).ended_normally, ending(t)), (True, ""))

    def test_a_failed_last_request_is_named_as_the_reason(self):
        t = trace([bash(1, "ls")], api_errors=[{"ts": 9.0, "actor": "main", "error": "authentication_failed",
                                                "text": "Not logged in"}])
        self.assertEqual(collect(t).ending, "the last model request failed")

    def test_open_last_call_means_not_ended_normally(self):
        s = collect(trace([bash(1, "ls"), bash(2, "sleep 999", ended=None)]))
        self.assertFalse(s.ended_normally)

    def test_an_earlier_open_call_does_not_count(self):
        self.assertTrue(collect(trace([bash(1, "sleep 999", ended=None), bash(2, "ls")])).ended_normally)

    def test_api_error_as_the_last_word_means_not_ended_normally(self):
        t = trace([bash(1, "ls")], api_errors=[{"ts": 9.0, "actor": "main", "error": "authentication_failed",
                                                "text": "Not logged in · Please run /login"}])
        self.assertFalse(collect(t).ended_normally)

    def test_api_error_followed_by_more_work_is_normal(self):
        t = trace([bash(1, "ls")], api_errors=[{"ts": 9.0, "actor": "main", "error": "server_error",
                                                "text": "API Error: Connection lost"}])
        t.actors["main"].calls.append(ApiCall("c1", "m-test", 12.0, Usage(output=5)))
        self.assertTrue(collect(t).ended_normally)

    def test_final_failure_is_the_failed_request_that_nothing_followed(self):
        earlier = {"ts": 3.0, "actor": "main", "error": "server_error", "text": "API Error: Connection lost"}
        last = {"ts": 9.0, "actor": "main", "error": "authentication_failed", "text": "Not logged in"}
        t = trace([bash(1, "ls")], api_errors=[earlier, last])
        self.assertEqual(final_failure(t), last)
        t.actors["main"].calls.append(ApiCall("c1", "m-test", 12.0, Usage(output=5)))
        self.assertIsNone(final_failure(t), "the session got past it")
        self.assertIsNone(final_failure(trace([bash(1, "ls")])))
        self.assertIsNone(final_failure(Trace(harness="claude", session_id="sid")))

    def test_api_error_inside_a_subagent_does_not_end_the_session(self):
        t = trace([bash(1, "ls")], api_errors=[{"ts": 9.0, "actor": "a1", "error": "server_error", "text": "x"}])
        self.assertTrue(collect(t).ended_normally)


class WriteTest(unittest.TestCase):
    def test_edit_and_git_push_are_writes_git_status_is_not(self):
        s = collect(trace([step(1, "Edit", {"file_path": "a.py"}), bash(2, "git push origin main"),
                           bash(3, "git status")]))
        self.assertEqual((s.writes, s.write_examples), (2, ["m01", "m02"]))

    def test_write_tools(self):
        self.assertEqual(sorted(WRITE_TOOLS), ["Edit", "MultiEdit", "NotebookEdit", "Write", "apply_patch"])
        for tool in WRITE_TOOLS:
            self.assertTrue(is_write(step(1, tool, {"file_path": "x"})), tool)
        self.assertFalse(is_write(step(1, "Read", {"file_path": "x"})))

    def test_mutating_shell_commands(self):
        for command in [
            "git push", "git commit -m x", "git -C /repo merge main", "cd r && git rebase main", "git reset --hard",
            "git tag v1", "rm -rf build", "ls; rm x", "mv a b", "gh pr create --fill", "gh issue comment 3 -b hi",
            "gh release create v1", "endorctl api create -r Policy", "npx -y endorctl api delete -r Policy --uuid 1",
            "npm install left-pad", "pnpm add x", "yarn remove x", "npm publish", "pip install requests",
            "pip3 install -r requirements.txt", "kubectl apply -f x.yaml", "kubectl delete pod p",
            "curl -s -X POST https://x/y -d '{}'", "curl --request DELETE https://x/y", "curl -XPUT https://x",
            # found by review: the verb after an option, the method after the address, data without a method
            "kubectl -n prod delete pod p", "git --no-pager commit -m x", "endorctl -n ns api delete -r Policy --uuid 1",
            "curl https://x/y -X DELETE", "curl -sX POST https://x/y", "curl -s https://x/y -d 'a=1'",
            "curl -s https://x/y \\\n  -H 'A: b' \\\n  --data-raw '{}'", "curl -F file=@a.txt https://x/upload",
            "echo done > ~/.zshrc", "printf x >> notes.md", "sed -i 's/a/b/' app.py", "sed -i.bak -e s/a/b/ app.py",
            "terraform apply -auto-approve", "terraform -chdir=infra destroy", "ls | tee listing.txt",
            "sudo rm -rf build", "FOO=1 git push", "find . -name '*.pyc' -delete", "find . -name x -exec rm {} \\;",
            "bash -c 'git push origin main'", "ls | xargs -n 1 rm", "if true; then rm x; fi", "npx -y npm publish",
            "echo $(git commit -m x)", "cat > config.yml <<'EOF'\nkey: value\nEOF",
        ]:
            self.assertTrue(is_write(bash(1, command)), command)

    def test_read_only_shell_commands(self):
        for command in [
            "git status", "git log --oneline -5", "git diff main...HEAD", "ls -la /tmp/form x", "grep -rm 5 foo .",
            "echo confirm", "npm run test", "npm ls", "pip list", "kubectl get pods", "curl -s https://x/y",
            "gh pr view 12", "gh issue list", "endorctl api list -r Finding", "cat permissions.txt", "",
            "git merge-base main HEAD", "git commit-graph verify", "npm installed-check",
            # found by review: a verb that is only an argument, a listing, and writes that change nothing lasting
            "echo rm is dangerous", "echo 'git push'", 'grep -rn "rm -rf" docs', "git tag --list", "git tag -l 'v*'",
            "git tag", "git log --grep commit", "kubectl get pods -n delete", "terraform plan", "sed -n '1,5p' app.py",
            "ls > /dev/null 2>&1", "ls 2>/dev/null", "echo x > /tmp/scratch.txt", "ls | tee /tmp/listing.txt",
            "rm -rf /tmp/scratch", "mv /tmp/a /tmp/b", "curl -s -o /tmp/out.json https://x/y", "curl -X GET https://x",
            "python3 - <<'EOF'\nimport os\nprint('rm -rf nothing')\nEOF", "cat <<EOF\ngit push\nEOF",
            "# rm -rf build", "ls -la # then rm it",
        ]:
            self.assertFalse(is_write(bash(1, command)), command)

    def test_mcp_create_is_a_write_get_is_not(self):
        s = collect(trace([step(1, "mcp__plugin_atlassian_atlassian__createJiraIssue", {"summary": "x"}),
                           step(2, "mcp__plugin_atlassian_atlassian__getJiraIssue", {"issueIdOrKey": "QA-1"})]))
        self.assertEqual(s.writes, 1)

    def test_mcp_verbs(self):
        for name in ["createJiraIssue", "addOrEditJiraIssueComment", "slack_send_message", "slack_add_reaction",
                     "executeWrite", "executeDestructive", "transitionJiraIssue", "updateConfluenceContent",
                     "slack_schedule_message", "Delete_item"]:
            self.assertTrue(is_write(step(1, "mcp__srv__" + name, {})), name)
        for name in ["getJiraIssue", "searchJiraIssuesUsingJql", "slack_read_channel", "executeRead",
                     "slack_get_file_upload_url", "discover", "list_pages", "address_lookup", "postpone",
                     "editor_state", "sender_info", "complete_authentication", "execute_read", "list_comments",
                     "merged_pull_requests"]:
            self.assertFalse(is_write(step(1, "mcp__srv__" + name, {})), name)
        for name in ["merge_pull_request", "push_files", "execute_sql", "slack_complete_file_upload",
                     "github_fork_repository", "renameBranch"]:
            self.assertTrue(is_write(step(1, "mcp__srv__" + name, {})), name)

    def test_a_blocked_write_is_not_a_write(self):
        s = collect(trace([bash(1, "rm -rf /", permission="reject", is_error=True)]))
        self.assertEqual((s.writes, s.write_examples), (0, []))

    def test_an_edit_that_failed_wrote_nothing(self):
        s = collect(trace([step(1, "Edit", {"file_path": "a.py"}, is_error=True),
                           step(2, "Write", {"file_path": "b.py"}, is_error=True),
                           step(3, "mcp__srv__createJiraIssue", {"summary": "x"}, is_error=True),
                           step(4, "Edit", {"file_path": "c.py"})]))
        self.assertEqual((s.writes, s.write_examples), (1, ["m04"]))

    def test_a_shell_command_that_failed_may_still_have_written(self):
        self.assertEqual(collect(trace([bash(1, "rm a b", is_error=True)])).writes, 1)

    def test_write_examples_stop_at_five(self):
        s = collect(trace([step(n, "Write", {"file_path": "f%d" % n}) for n in range(1, 9)]))
        self.assertEqual((s.writes, len(s.write_examples)), (8, 5))

    def test_the_lists_are_plain_data_the_owner_can_extend(self):
        self.assertTrue(all(isinstance(verbs, set) for verbs in SHELL_WRITES.values()))
        self.assertTrue(all(isinstance(options, set) for options in VALUE_OPTIONS.values()))
        self.assertIsInstance(MUTATING_MCP_VERB, str)
        self.assertFalse(is_write(bash(1, "helm -n prod uninstall api")))
        SHELL_WRITES["helm"] = {"install", "upgrade", "uninstall"}
        VALUE_OPTIONS["helm"] = {"-n", "--namespace"}
        try:
            self.assertTrue(is_write(bash(1, "helm -n prod uninstall api")))
            self.assertFalse(is_write(bash(1, "helm -n uninstall list")))
        finally:
            del SHELL_WRITES["helm"], VALUE_OPTIONS["helm"]


class ExpectedAgentTest(unittest.TestCase):
    def dispatched(self, subagent_type="endor-labs-agent-kit:findings-browser", tool="Agent", **kw):
        return trace([step(1, tool, {"subagent_type": subagent_type, "prompt": "p"})], **kw)

    def test_expected_agent_matches_across_naming_styles(self):
        s = collect(self.dispatched(), expect_agent="endor-findings-browser-agent")
        self.assertTrue(s.expected_agent_invoked)
        self.assertEqual(s.expected_agent, "endor-findings-browser-agent")
        self.assertTrue(collect(self.dispatched(tool="Task"), expect_agent="Findings-Browser").expected_agent_invoked)

    def test_expected_agent_not_invoked(self):
        s = collect(self.dispatched("endor-labs-agent-kit:troubleshooting"), expect_agent="endor-findings-browser-agent")
        self.assertFalse(s.expected_agent_invoked)
        self.assertFalse(collect(trace([bash(1, "ls")]), expect_agent="findings-browser").expected_agent_invoked)

    def test_expected_agent_inferred_from_prompt(self):
        s = collect(self.dispatched(prompt="use endor-findings-browser-agent to give me critical and high findings"))
        self.assertEqual(s.expected_agent, "endor-findings-browser-agent")
        self.assertTrue(s.expected_agent_invoked)

    def test_other_ways_of_naming_the_agent_in_a_prompt(self):
        for prompt, name in [("Use troubleshooting agent to diagnose the scan", "troubleshooting"),
                             ("please use the findings-browser subagent for this", "findings-browser"),
                             ("use the kit:dependency-reviewer agent and report", "kit:dependency-reviewer")]:
            self.assertEqual(collect(trace([], prompt=prompt)).expected_agent, name, prompt)

    def test_no_agent_phrase_means_none(self):
        s = collect(self.dispatched(prompt="use the table below to answer"))
        self.assertIsNone(s.expected_agent)
        self.assertIsNone(s.expected_agent_invoked)

    def test_session_launched_as_the_agent_counts_as_invoked(self):
        t = trace([bash(1, "ls")], main_agent="endor-labs-agent-kit:continuous-pentesting")
        self.assertTrue(collect(t, expect_agent="continuous-pentesting").expected_agent_invoked)
        self.assertFalse(collect(t, expect_agent="findings-browser").expected_agent_invoked)

    def test_a_dispatch_that_failed_or_was_refused_did_not_invoke_the_agent(self):
        for outcome in ({"is_error": True, "result_text": "Agent type 'kit:findings-browser' not found"},
                        {"is_error": True, "permission": "reject"}):
            t = trace([step(1, "Agent", {"subagent_type": "kit:findings-browser", "prompt": "p"}, **outcome)])
            self.assertFalse(collect(t, expect_agent="findings-browser").expected_agent_invoked, outcome)

    def test_an_agent_that_ran_and_then_failed_was_still_invoked(self):
        t = trace([step(1, "Agent", {"subagent_type": "kit:findings-browser", "prompt": "p"}, is_error=True)])
        t.actors["a1"] = Actor(key="a1", kind="subagent", name="kit:findings-browser", steps=[bash(1, "ls", actor="a1")])
        self.assertTrue(collect(t, expect_agent="findings-browser").expected_agent_invoked)

    def test_a_dispatch_inside_a_subagent_counts(self):
        t = trace([bash(1, "ls")])
        t.actors["a1"] = Actor(key="a1", kind="subagent", name="kit:outer",
                               steps=[step(1, "Agent", {"subagent_type": "kit:inner"}, actor="a1")])
        self.assertTrue(collect(t, expect_agent="inner").expected_agent_invoked)


class RepeatTest(unittest.TestCase):
    def test_three_identical_calls_count_once(self):
        s = collect(trace([bash(n, "npm test") for n in range(1, 5)] + [bash(5, "ls"), bash(6, "ls")]))
        self.assertEqual(s.repeated_calls, 1)

    def test_identical_calls_in_different_actors_are_not_a_group(self):
        t = trace([bash(1, "npm test"), bash(2, "npm test")])
        t.actors["a1"] = Actor(key="a1", kind="subagent", name="kit:x", steps=[bash(1, "npm test", actor="a1")])
        self.assertEqual(collect(t).repeated_calls, 0)

    def test_argument_order_does_not_matter(self):
        s = collect(trace([step(1, "Grep", {"pattern": "x", "path": "src"}), step(2, "Grep", {"path": "src", "pattern": "x"}),
                           step(3, "Grep", {"pattern": "x", "path": "src"})]))
        self.assertEqual(s.repeated_calls, 1)


    def test_a_new_description_each_time_does_not_hide_a_repeat(self):
        again = [step(n, "Bash", {"command": "npm test", "description": "Run the tests, attempt %d" % n})
                 for n in range(1, 4)]
        self.assertEqual(collect(trace(again)).repeated_calls, 1)
        self.assertEqual(repeat_key(again[0]), repeat_key(again[2]))
        self.assertNotEqual(repeat_key(again[0]), repeat_key(bash(4, "npm run lint")))


class VerdictTest(unittest.TestCase):
    def test_verdict_returns_a_known_level(self):
        s = collect(trace([bash(1, "ls")]))
        self.assertIsInstance(s, Signals)
        found = verdict(s)
        self.assertIsInstance(found, Verdict)
        self.assertIn(found.level, ("PASS", "WARN", "FAIL"))
        self.assertTrue(found.reason)


if __name__ == "__main__":
    unittest.main()
