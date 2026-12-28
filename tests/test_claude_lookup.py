import os
import tempfile
import unittest
from pathlib import Path

from debrief.adapters.claude import AmbiguousSession, SessionNotFound, find_session, newest_session_for_cwd
from tests.helpers import T, TranscriptBuilder

ID_A = "11111111-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
ID_B = "11112222-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


class LookupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name)
        self.a = TranscriptBuilder(self.p / "-work-a", session_id=ID_A, cwd="/work/a")
        self.b = TranscriptBuilder(self.p / "-work-b", session_id=ID_B, cwd="/work/b")
        self.a.prompt("x", T(0))
        self.b.prompt("y", T(0))

    def test_find_by_full_id(self):
        self.assertEqual(find_session(ID_B, projects_dir=self.p), self.b.path)

    def test_find_by_unique_partial(self):
        self.assertEqual(find_session("bbbbb", projects_dir=self.p), self.b.path)

    def test_ambiguous_partial_lists_matches(self):
        with self.assertRaises(AmbiguousSession) as cm:
            find_session("1111", projects_dir=self.p)
        self.assertEqual(len(cm.exception.matches), 2)
        self.assertEqual(sorted(cm.exception.matches), sorted([self.a.path, self.b.path]))

    def test_not_found(self):
        with self.assertRaises(SessionNotFound):
            find_session("nope", projects_dir=self.p)

    def test_missing_projects_dir_is_not_found(self):
        with self.assertRaises(SessionNotFound):
            find_session("1111", projects_dir=self.p / "does-not-exist")

    def test_existing_path_is_returned_as_is(self):
        self.assertEqual(find_session(str(self.a.path), projects_dir=self.p / "elsewhere"), self.a.path)

    def test_exact_id_wins_over_a_longer_id_that_contains_it(self):
        short = TranscriptBuilder(self.p / "-work-a", session_id="sess", cwd="/work/a")
        TranscriptBuilder(self.p / "-work-a", session_id="sess-2", cwd="/work/a")
        self.assertEqual(find_session("sess", projects_dir=self.p), short.path)

    def test_subagent_transcripts_are_not_sessions(self):
        self.a.subagent("abc", "kit:x", "toolu_1").prompt("p", T(1), origin=None)
        with self.assertRaises(SessionNotFound):
            find_session("agent-abc", projects_dir=self.p)

    def stamp(self, builder, when):
        os.utime(str(builder.path), (when, when))

    def test_newest_session_for_cwd(self):
        older = self.a
        newer = TranscriptBuilder(self.p / "-work-a", session_id="33333333-cccc-4ccc-8ccc-cccccccccccc", cwd="/work/a")
        newer.prompt("z", T(5))
        self.stamp(older, 1000)
        self.stamp(newer, 2000)
        self.stamp(self.b, 3000)
        self.assertEqual(newest_session_for_cwd("/work/a", projects_dir=self.p), newer.path)
        self.assertEqual(newest_session_for_cwd("/work/b", projects_dir=self.p), self.b.path)

    def test_newest_session_for_cwd_reads_the_rows_not_the_folder_name(self):
        odd = TranscriptBuilder(self.p / "renamed-folder", session_id="44444444-dddd-4ddd-8ddd-dddddddddddd",
                                cwd="/work/odd")
        odd.raw({"type": "custom-title", "customTitle": "t"})
        odd.prompt("q", T(0))
        self.assertEqual(newest_session_for_cwd("/work/odd", projects_dir=self.p), odd.path)

    def test_newest_session_for_unknown_cwd_is_not_found(self):
        with self.assertRaises(SessionNotFound):
            newest_session_for_cwd("/work/none", projects_dir=self.p)


if __name__ == "__main__":
    unittest.main()
