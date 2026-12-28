import unittest
from pathlib import Path

from debrief.analyze import ScopeStats, active_seconds, busy_seconds, recorded_cost, scope_stats, timeline
from debrief.cost import load_prices
from debrief.model import Actor, ApiCall, Step, Trace, Turn, Usage

TABLE = load_prices(Path(__file__).parent / "fixtures" / "prices.json")


def step(id, started, ended, actor="main", tool="Bash", **kw):
    return Step(id=id, tool_use_id="toolu_" + id, actor=actor, tool=tool, input={}, started=started, ended=ended, **kw)


def call(id, ts, model="m-test", **usage):
    return ApiCall(id=id, model=model, ts=ts, usage=Usage(**usage))


def two_actor_trace():
    main = Actor(key="main", kind="main", name="main", started=100.0, ended=120.0,
                 steps=[step("m01", 102.0, 105.0), step("m02", 110.0, 114.0, tool="Agent", child_actor="a1")],
                 calls=[call("c1", 101.0, input=1000, output=500), call("c2", 119.0, output=100)],
                 models=["m-test"])
    sub = Actor(key="a1", kind="subagent", name="kit:findings-browser", parent="main", parent_step="m02",
                started=110.5, ended=113.5, steps=[step("a1.01", 111.0, 112.0, actor="a1")],
                calls=[call("c3", 110.6, output=300, cache_read=10000)], models=["m-test"])
    return Trace(harness="claude", session_id="sid", started=100.0, ended=120.0,
                 turns=[Turn(0, "go", "prompt", 100.0)], actors={"main": main, "a1": sub})


class BusyTest(unittest.TestCase):
    def test_busy_seconds_merges_overlaps(self):
        self.assertEqual(busy_seconds([(0, 10), (5, 12), (20, 21)]), 13)

    def test_busy_seconds_of_nothing_is_zero(self):
        self.assertEqual(busy_seconds([]), 0)

    def test_busy_seconds_ignores_order_and_nesting(self):
        self.assertEqual(busy_seconds([(20, 21), (0, 10), (2, 3)]), 11)


class ScopeStatsTest(unittest.TestCase):
    def test_scope_rows_then_total(self):
        rows = scope_stats(two_actor_trace(), TABLE)
        self.assertIsInstance(rows[0], ScopeStats)
        self.assertEqual([r.key for r in rows], ["main", "a1", "total"])
        self.assertEqual((rows[0].tool_s, rows[0].model_s, rows[0].tool_calls), (7.0, 13.0, 2))
        self.assertEqual((rows[0].wall_s, rows[0].api_calls, rows[0].models), (20.0, 2, ["m-test"]))
        self.assertEqual(rows[2].usage.output, rows[0].usage.output + rows[1].usage.output)
        self.assertAlmostEqual(rows[2].cost, rows[0].cost + rows[1].cost)
        self.assertAlmostEqual(rows[0].cost, (1000 * 2.0 + 600 * 10.0) / 1e6)
        self.assertEqual((rows[2].wall_s, rows[2].tool_s, rows[2].model_s), (20.0, None, None))
        self.assertEqual((rows[2].api_calls, rows[2].tool_calls), (3, 3))

    def test_labels_name_the_agent(self):
        trace = two_actor_trace()
        rows = scope_stats(trace, TABLE)
        self.assertEqual([r.label for r in rows], ["Main session", "a1 · findings-browser", "Total"])
        trace.main_agent = "kit:pentest"
        self.assertEqual(scope_stats(trace, TABLE)[0].label, "Main session (pentest)")

    def test_parallel_calls_are_not_double_counted(self):
        trace = two_actor_trace()
        trace.actors["main"].steps = [step("m01", 102.0, 106.0), step("m02", 103.0, 107.0)]
        self.assertEqual(scope_stats(trace, TABLE)[0].tool_s, 5.0)

    def test_unpriced_model_makes_cost_none_and_is_listed(self):
        trace = two_actor_trace()
        trace.actors["main"].calls.append(call("c9", 118.0, model="mystery-9", output=5))
        trace.actors["main"].calls.append(call("c10", 118.5, model="mystery-9", output=5))
        rows = scope_stats(trace, TABLE)
        self.assertIsNone(rows[0].cost)
        self.assertEqual(rows[0].unpriced_models, ["mystery-9"])
        self.assertIsNotNone(rows[1].cost)
        self.assertIsNone(rows[-1].cost)
        self.assertEqual(rows[-1].unpriced_models, ["mystery-9"])

    def test_open_step_adds_no_tool_time(self):
        trace = two_actor_trace()
        trace.actors["main"].steps.append(step("m03", 118.0, None))
        row = scope_stats(trace, TABLE)[0]
        self.assertEqual((row.tool_s, row.tool_calls), (7.0, 3))

    def test_errors_and_denials_are_counted(self):
        trace = two_actor_trace()
        trace.actors["main"].steps[0].is_error = True
        trace.actors["main"].steps[0].permission = "reject"
        trace.actors["a1"].steps[0].is_error = True
        rows = scope_stats(trace, TABLE)
        self.assertEqual([(r.errors, r.denials) for r in rows], [(1, 1), (1, 0), (2, 1)])

    def test_actor_without_timestamps_has_no_times(self):
        trace = Trace(harness="claude", session_id="sid", actors={"main": Actor(key="main", kind="main", name="main")})
        row = scope_stats(trace, TABLE)[0]
        self.assertEqual((row.wall_s, row.tool_s, row.model_s, row.cost), (None, 0.0, None, 0.0))

    def test_waiting_between_turns_is_idle_not_model_time(self):
        main = Actor(key="main", kind="main", name="main", started=0.0, ended=103.0,
                     steps=[step("m01", 2.0, 5.0)], calls=[call("c1", 1.0), call("c2", 6.0), call("c3", 103.0)])
        trace = Trace(harness="claude", session_id="sid", started=0.0, ended=103.0, actors={"main": main},
                      turns=[Turn(0, "go", "prompt", 0.0), Turn(1, "again", "prompt", 100.0)])
        row = scope_stats(trace, TABLE)[0]
        self.assertEqual((row.wall_s, row.idle_s, row.tool_s, row.model_s), (103.0, 94.0, 3.0, 6.0))
        self.assertEqual(active_seconds(trace), 9.0)

    def test_waiting_for_a_background_task_is_idle_for_main_but_the_session_is_active(self):
        main = Actor(key="main", kind="main", name="main", started=0.0, ended=60.0,
                     steps=[step("m01", 2.0, 3.0, background=True)], calls=[call("c1", 1.0), call("c2", 4.0), call("c3", 60.0)])
        trace = Trace(harness="claude", session_id="sid", started=0.0, ended=60.0, actors={"main": main},
                      turns=[Turn(0, "go", "prompt", 0.0), Turn(1, "task finished", "notification", 50.0)])
        self.assertEqual(scope_stats(trace, TABLE)[0].idle_s, 46.0)
        self.assertEqual(active_seconds(trace), 60.0)

    def test_active_seconds_without_times_is_none(self):
        self.assertIsNone(active_seconds(Trace(harness="claude", session_id="sid")))


class RecordedCostTest(unittest.TestCase):
    def test_no_harness_cost_gives_none(self):
        trace = two_actor_trace()
        self.assertIsNone(recorded_cost(trace, scope_stats(trace, TABLE)))

    def test_gap_between_recorded_and_estimated(self):
        trace = two_actor_trace()
        rows = scope_stats(trace, TABLE)
        trace.harness_cost = {"total_usd": rows[-1].cost + 0.5, "models": {}}
        found = recorded_cost(trace, rows)
        self.assertAlmostEqual(found["recorded"], rows[-1].cost + 0.5)
        self.assertAlmostEqual(found["estimated"], rows[-1].cost)
        self.assertAlmostEqual(found["gap"], 0.5)
        self.assertTrue(found["far_apart"])

    def test_close_totals_are_not_flagged(self):
        trace = two_actor_trace()
        rows = scope_stats(trace, TABLE)
        trace.harness_cost = {"total_usd": rows[-1].cost * 1.05, "models": {}}
        self.assertFalse(recorded_cost(trace, rows)["far_apart"])

    def test_recorded_total_without_an_estimate(self):
        trace = two_actor_trace()
        trace.actors["main"].calls.append(call("c9", 118.0, model="mystery-9", output=5))
        trace.harness_cost = {"total_usd": 1.0, "models": {}}
        found = recorded_cost(trace, scope_stats(trace, TABLE))
        self.assertEqual((found["recorded"], found["estimated"], found["gap"], found["far_apart"]), (1.0, None, None, False))


class TimelineTest(unittest.TestCase):
    def test_timeline_offsets_and_error_flag(self):
        tl = timeline(two_actor_trace())
        self.assertEqual(tl["lanes"][0]["bars"][0], {"id": "m01", "t0": 2.0, "t1": 5.0, "tool": "Bash", "error": False})
        self.assertEqual((tl["start"], tl["end"]), (0.0, 20.0))
        self.assertEqual([lane["key"] for lane in tl["lanes"]], ["main", "a1"])
        self.assertEqual(tl["lanes"][1]["label"], "a1 · findings-browser")
        self.assertEqual(tl["lanes"][1]["span"], [10.5, 13.5])
        self.assertEqual(tl["turns"], [{"t": 0.0, "kind": "prompt", "index": 0}])

    def test_open_steps_are_left_out_and_errors_are_flagged(self):
        trace = two_actor_trace()
        trace.actors["main"].steps[0].is_error = True
        trace.actors["main"].steps.append(step("m03", 118.0, None))
        bars = timeline(trace)["lanes"][0]["bars"]
        self.assertEqual([b["id"] for b in bars], ["m01", "m02"])
        self.assertTrue(bars[0]["error"])

    def test_timeline_of_an_empty_trace(self):
        tl = timeline(Trace(harness="claude", session_id="sid"))
        self.assertEqual((tl["start"], tl["end"], tl["lanes"], tl["turns"]), (0.0, 0.0, [], []))
        self.assertEqual(tl["idle"], [])

    def test_a_single_prompt_has_no_idle_stretch(self):
        self.assertEqual(timeline(two_actor_trace())["idle"], [])

    def test_the_wait_before_a_later_human_prompt_is_listed_as_idle(self):
        trace = two_actor_trace()
        trace.ended = trace.actors["main"].ended = 520.0
        trace.turns.append(Turn(1, "background task finished", "notification", 121.0))
        trace.turns.append(Turn(2, "next", "prompt", 500.0))
        trace.actors["main"].calls.append(call("c4", 510.0, output=10))
        # Nothing happened between the notification at +21s and the prompt at +400s.
        self.assertEqual(timeline(trace)["idle"], [[21.0, 400.0]])

    def test_a_prompt_that_arrives_while_a_call_is_running_is_not_idle(self):
        trace = two_actor_trace()
        trace.ended = trace.actors["main"].ended = 800.0
        trace.actors["main"].steps.append(step("m03", 130.0, 700.0))
        trace.turns.append(Turn(1, "typed while the command ran", "prompt", 500.0))
        self.assertEqual(timeline(trace)["idle"], [])
        self.assertEqual(active_seconds(trace), 700.0)

    def test_idle_starts_at_the_last_thing_that_happened(self):
        trace = two_actor_trace()
        trace.ended = trace.actors["main"].ended = 520.0
        trace.turns.append(Turn(1, "next", "prompt", 500.0))
        # The last recorded activity before the prompt is the call at 119.0, 19s in.
        self.assertEqual(timeline(trace)["idle"], [[19.0, 400.0]])
        self.assertEqual(active_seconds(trace), 420.0 - 381.0)


if __name__ == "__main__":
    unittest.main()
