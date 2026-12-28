import time
import unittest
from html.parser import HTMLParser

from debrief.markup import Html
from debrief.mdlite import opening, outline, render

HOSTILE = "<img src=x onerror=alert(1)>"


class Tags(HTMLParser):
    """Every element the markup opens, in order, plus the text a reader would see."""

    def __init__(self, markup):
        super().__init__(convert_charrefs=True)
        self.tags, self.attrs, self.words = [], [], []
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.append(dict(attrs))

    def handle_data(self, data):
        self.words.append(data)

    @property
    def text(self):
        return "".join(self.words)


class RenderTest(unittest.TestCase):
    def test_the_result_is_markup_already_safe_for_the_page(self):
        self.assertIsInstance(render("hello"), Html)
        self.assertEqual(render(""), "")

    def test_plain_lines_become_a_paragraph_that_keeps_its_line_breaks(self):
        self.assertEqual(render("Total: 5\nFailed: 2"), "<p>Total: 5<br>Failed: 2</p>")

    def test_a_blank_line_starts_a_new_paragraph(self):
        self.assertEqual(render("one\n\n\ntwo"), "<p>one</p><p>two</p>")

    def test_bold_code_and_emphasis(self):
        self.assertEqual(render("**Verdict:** ran `ls -la` and it was *fine*."),
                         "<p><strong>Verdict:</strong> ran <code>ls -la</code> and it was <em>fine</em>.</p>")

    def test_code_inside_bold(self):
        self.assertEqual(render("**Your `endorctl` may not accept it.** Next."),
                         "<p><strong>Your <code>endorctl</code> may not accept it.</strong> Next.</p>")

    def test_stars_and_underscores_in_ordinary_text_are_left_alone(self):
        text = "2 * 3 * 4 and snake_case_name and __init__ and a*b"
        self.assertEqual(render(text), "<p>%s</p>" % text)

    def test_nothing_inside_a_code_span_is_read_as_markup(self):
        self.assertEqual(render("use `**kwargs` here"), "<p>use <code>**kwargs</code> here</p>")

    def test_a_link_keeps_its_words_and_shows_the_address_without_linking_to_it(self):
        out = render("See the [HTML report](https://example.test/r.html) now.")
        self.assertEqual(out, "<p>See the HTML report (https://example.test/r.html) now.</p>")
        self.assertNotIn("<a", out)

    def test_headings_sit_below_the_pages_own_section_headings(self):
        self.assertEqual(render("# Top\n## Second\n### Third\n###### Sixth"),
                         "<h3>Top</h3><h3>Second</h3><h4>Third</h4><h4>Sixth</h4>")
        self.assertEqual(render("#hashtag and #1"), "<p>#hashtag and #1</p>")

    def test_closing_marks_after_a_heading_are_dropped_and_a_name_ending_in_one_is_kept(self):
        self.assertEqual(render("## Result ##"), "<h3>Result</h3>")
        self.assertEqual(render("## Result   ###   "), "<h3>Result</h3>")
        self.assertEqual(render("# Notes on C#"), "<h3>Notes on C#</h3>")
        self.assertEqual(render("# #"), "<h3></h3>")
        self.assertEqual(outline("## One ##\n## Two"), ["One", "Two"])

    def test_a_bulleted_list(self):
        self.assertEqual(render("Found:\n- one\n- **two**\n* three"),
                         "<p>Found:</p><ul><li>one</li><li><strong>two</strong></li><li>three</li></ul>")

    def test_a_numbered_list_keeps_the_number_it_starts_at(self):
        self.assertEqual(render("1. one\n2. two"), "<ol><li>one</li><li>two</li></ol>")
        self.assertEqual(render("4. four\n5) five"), '<ol start="4"><li>four</li><li>five</li></ol>')

    def test_an_indented_item_is_marked_as_nested_and_a_wrapped_line_stays_in_its_item(self):
        self.assertEqual(render("- one\n  - inner\n    more of inner\n- two"),
                         '<ul><li>one</li><li class="in1">inner<br>more of inner</li><li>two</li></ul>')

    def test_blank_lines_between_items_do_not_break_the_list(self):
        self.assertEqual(render("1. one\n\n2. two\n\nafter"), "<ol><li>one</li><li>two</li></ol><p>after</p>")

    def test_a_fenced_block_is_left_exactly_as_written(self):
        out = render("Run:\n```bash\necho **hi** | grep `x`\n\n# not a heading\n```\ndone")
        self.assertEqual(out, "<p>Run:</p><pre><code>echo **hi** | grep `x`\n\n# not a heading</code></pre><p>done</p>")

    def test_a_fence_left_open_runs_to_the_end(self):
        self.assertEqual(render("```\na\nb"), "<pre><code>a\nb</code></pre>")

    def test_a_table(self):
        out = render("| # | Finding | Sev |\n|---|:--|--:|\n| 1 | `sqli` | **High** |\n| 2 | xss |\nafter")
        self.assertEqual(out, (
            '<div class="tablewrap"><table><thead><tr><th>#</th><th>Finding</th><th>Sev</th></tr></thead><tbody>'
            "<tr><td>1</td><td><code>sqli</code></td><td><strong>High</strong></td></tr>"
            "<tr><td>2</td><td>xss</td><td></td></tr></tbody></table></div><p>after</p>"))

    def test_a_line_with_a_bar_but_no_rule_under_it_is_just_text(self):
        self.assertEqual(render("a | b\nc | d"), "<p>a | b<br>c | d</p>")

    def test_a_rule_and_a_quote(self):
        self.assertEqual(render("above\n\n---\n> quoted **text**\n> more"),
                         "<p>above</p><hr><blockquote>quoted <strong>text</strong><br>more</blockquote>")

    def test_markup_in_the_text_is_escaped_everywhere(self):
        text = "\n".join([
            HOSTILE, "# " + HOSTILE, "- " + HOSTILE, "> " + HOSTILE, "**%s** `%s` *%s*" % (HOSTILE, HOSTILE, HOSTILE),
            "[%s](javascript:alert(1))" % HOSTILE, "| %s |\n|---|\n| %s |" % (HOSTILE, HOSTILE), "```\n%s\n```" % HOSTILE])
        out = render(text)
        seen = Tags(out)
        self.assertNotIn("img", seen.tags)
        self.assertNotIn("a", seen.tags)
        self.assertNotIn("<img", out)
        self.assertEqual(seen.text.count(HOSTILE), 11)
        self.assertEqual([a for a in seen.attrs if a], [{"class": "tablewrap"}])


class OutlineTest(unittest.TestCase):
    def test_headings_are_listed_in_order_without_their_markup(self):
        text = "intro\n\n## Read **before** running\ntext\n## The `plan` format\n```\n# a comment, not a heading\n```\n## Counts"
        self.assertEqual(outline(text), ["Read before running", "The plan format", "Counts"])

    def test_only_the_top_level_of_sections_is_listed(self):
        self.assertEqual(outline("## A\n### a1\n### a2\n## B\n#### deep"), ["A", "B"])

    def test_a_lone_top_heading_is_a_title_so_the_level_under_it_is_listed(self):
        self.assertEqual(outline("# Report\n## One\ntext\n## Two\n### two-a"), ["One", "Two"])
        self.assertEqual(outline("# Only a title\ntext"), ["Only a title"])

    def test_no_headings_no_outline(self):
        self.assertEqual(outline("just\ntext"), [])


class OpeningTest(unittest.TestCase):
    def test_a_short_text_is_all_opening(self):
        self.assertEqual(opening("Done.\n\nAll 3 passed.", 360), ("Done.\n\nAll 3 passed.", ""))

    def test_the_opening_is_whole_blocks_up_to_the_cap(self):
        first = "**Verdict: pass.** I selected 20 of the 36 findings and wrote a plan for each."
        second = "## Read before running\n\n1. one thing\n2. another thing"
        text = first + "\n\n" + second + "\n\n" + "word " * 200
        start, rest = opening(text, 360)
        self.assertEqual(start, first + "\n\n" + second)
        self.assertTrue(rest.startswith("word word"))
        self.assertLessEqual(len(start), 360)

    def test_a_heading_is_never_left_hanging_at_the_end_of_the_opening(self):
        first = "Summary sentence that stands alone and says what happened in the run."
        text = first + "\n\n## Details\n\n" + "word " * 200
        start, rest = opening(text, 120)
        self.assertEqual(start, first)
        self.assertTrue(rest.startswith("## Details"))

    def test_a_long_first_paragraph_is_cut_at_the_end_of_a_sentence(self):
        text = "First sentence here. Second sentence follows it. " + "third " * 100
        start, rest = opening(text, 80)
        self.assertEqual(start, "First sentence here. Second sentence follows it.")
        self.assertTrue(rest)

    def test_with_no_sentence_to_stop_at_it_is_cut_at_a_word_and_says_so(self):
        text = "word " * 100
        start, rest = opening(text, 52)
        self.assertEqual(start, "word " * 9 + "word…")
        self.assertTrue(rest)

    def test_a_long_first_list_keeps_the_items_that_fit(self):
        text = "\n".join("- item number %d" % n for n in range(50))
        start, rest = opening(text, 60)
        self.assertEqual(start, "- item number 0\n- item number 1\n- item number 2")
        self.assertTrue(rest.startswith("- item number 3"))

    def test_a_leading_heading_comes_with_the_block_under_it(self):
        text = "## Result\n\nIt passed.\n\n" + "word " * 200
        self.assertEqual(opening(text, 60)[0], "## Result\n\nIt passed.")

    def test_a_code_block_is_not_cut_open(self):
        text = "Ran it:\n\n```\n" + "line\n" * 100 + "```\n\nafter"
        start, rest = opening(text, 40)
        self.assertEqual(start, "Ran it:")
        self.assertTrue(rest.startswith("```"))


class SpeedTest(unittest.TestCase):
    """Text nobody writes on purpose still turns up, and must not hold the report up."""

    LINES = {
        "a heading with a long gap in it": "# a" + " " * 2000 + "b",
        "bold that is opened and never closed": "**a " * 16000,
        "brackets that are opened and never closed": "[a" * 16000,
        "addresses that are opened and never closed": "[a](b" * 12000,
        "code marks of every length": " ".join("`" * k for k in range(1, 250)) + " x",
        "a long gap under a table row": "| a |\n" + " " * 20000 + "|x",
        "a table divider with a long gap in it": "| a |\n|---" + " " * 20000 + "x",
        "stars": "*a " * 20000,
        "nothing but marks": "#" * 30000 + "\n" + "-" * 30000 + "\n" + "> " * 15000,
    }

    def test_no_text_takes_long_to_read(self):
        for name, text in self.LINES.items():
            with self.subTest(name):
                started = time.perf_counter()
                render(text)
                outline(text)
                opening(text)
                self.assertLess(time.perf_counter() - started, 1.0)

    def test_ordinary_text_reads_the_same_at_any_length(self):
        line = "The **quick** `brown` fox [jumps](http://x.test/a) over *the* lazy dog."
        want = ("The <strong>quick</strong> <code>brown</code> fox jumps (http://x.test/a) over <em>the</em> lazy dog.")
        self.assertEqual(render(line), "<p>%s</p>" % want)
        self.assertEqual(render(" ".join([line] * 400)), "<p>%s</p>" % " ".join([want] * 400))


if __name__ == "__main__":
    unittest.main()
