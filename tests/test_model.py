import json
import tempfile
import unittest
from pathlib import Path

from debrief.model import Actor, ApiCall, Step, Trace, Turn, Usage, parse_ts
from tests.helpers import T, TranscriptBuilder, text, tool_use, usage


class ParseTsTest(unittest.TestCase):
    def test_parse_ts_handles_z_and_fraction(self):
        a = parse_ts("2026-12-24T10:00:00.000Z")
        b = parse_ts("2026-12-24T10:00:01.500Z")
        self.assertAlmostEqual(b - a, 1.5)
        self.assertIsNone(parse_ts(None))
        self.assertIsNone(parse_ts("garbage"))

    def test_parse_ts_applies_a_numeric_offset(self):
        self.assertAlmostEqual(
            parse_ts("2026-12-24T15:30:00+05:30"), parse_ts("2026-12-24T10:00:00Z")
        )


class UsageTest(unittest.TestCase):
    def test_usage_tokens_exclude_cache_reads(self):
        u = Usage(input=1, output=2, cache_write_5m=3, cache_write_1h=4, cache_read=5)
        self.assertEqual(u.tokens, 10)
        u.add(Usage(input=10, cache_read=100))
        self.assertEqual((u.input, u.cache_read), (11, 105))


class TraceTest(unittest.TestCase):
    def test_trace_round_trips_through_json(self):
        step = Step(
            id="m01", tool_use_id="toolu_1", actor="main", tool="Agent",
            input={"subagent_type": "kit:x", "nested": {"k": [1, 2]}},
            started=10.0, ended=12.5, child_actor="a1",
        )
        call = ApiCall(id="msg_1", model="claude-opus-5-6", ts=9.0, usage=Usage(input=3, output=4))
        main = Actor(key="main", kind="main", name="main", steps=[step], calls=[call])
        sub = Actor(
            key="a1", kind="subagent", name="kit:x", parent="main", parent_step="m01",
            steps=[Step(id="a1.01", tool_use_id="toolu_2", actor="a1", tool="Bash", input={"command": "ls"})],
            calls=[ApiCall(id="msg_2", model="claude-haiku-5-5", ts=10.5, usage=Usage(output=9))],
        )
        t = Trace(
            harness="claude", session_id="sid", title="t",
            turns=[Turn(index=0, prompt="hi", kind="prompt", ts=8.0, duration_ms=5)],
            actors={"main": main, "a1": sub},
            compactions=[{"ts": 1.0, "trigger": "auto"}], notes=["n"],
        )
        again = Trace.from_dict(json.loads(json.dumps(t.to_dict())))
        self.assertEqual(again, t)
        self.assertEqual(list(again.actors), ["main", "a1"])

    def test_from_dict_ignores_unknown_keys(self):
        d = Trace(harness="claude", session_id="sid").to_dict()
        d["added_in_a_later_version"] = 1
        self.assertEqual(Trace.from_dict(d).session_id, "sid")

    def test_step_duration(self):
        s = Step(id="m01", tool_use_id="t", actor="main", tool="Bash", input={}, started=2.0, ended=5.0)
        self.assertEqual(s.duration, 3.0)
        s.ended = None
        self.assertIsNone(s.duration)


class BuilderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.b = TranscriptBuilder(Path(self.tmp.name))

    def rows(self, path=None):
        return [json.loads(line) for line in (path or self.b.path).read_text().splitlines()]

    def test_builder_writes_one_row_per_block(self):
        self.b.assistant(
            "msg_1",
            [text("hi"), tool_use("toolu_1", "Bash", {"command": "ls"})],
            T(0),
            usage=usage(input=5, output=7),
        )
        rows = self.rows()
        self.assertEqual([r["message"]["id"] for r in rows], ["msg_1", "msg_1"])
        self.assertEqual([len(r["message"]["content"]) for r in rows], [1, 1])
        self.assertEqual([r["apiBlockIndex"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["message"]["usage"], rows[1]["message"]["usage"])
        self.assertEqual(rows[0]["message"]["usage"]["input_tokens"], 5)

    def test_builder_subagent_writes_meta_and_sidechain_rows(self):
        sub = self.b.subagent("abc", "kit:x", "toolu_9", description="d", finished=False)
        sub.prompt("do it", T(1))
        meta = json.loads((sub.path.parent / "agent-abc.meta.json").read_text())
        self.assertEqual((meta["agentType"], meta["toolUseId"], meta["finished"]), ("kit:x", "toolu_9", False))
        self.assertEqual(sub.path.parent, self.b.path.with_suffix("") / "subagents")
        row = self.rows(sub.path)[0]
        self.assertEqual((row["isSidechain"], row["agentId"]), (True, "abc"))

    def test_builder_prompt_origin_forms(self):
        self.b.prompt("typed", T(0))
        self.b.prompt("old style", T(1), origin=None)
        rows = self.rows()
        self.assertEqual(rows[0]["origin"], {"kind": "human"})
        self.assertNotIn("origin", rows[1])


if __name__ == "__main__":
    unittest.main()
