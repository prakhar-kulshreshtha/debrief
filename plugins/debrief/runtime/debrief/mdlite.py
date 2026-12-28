"""A small, safe reading of Markdown for text a model wrote.

It covers what final answers actually use: paragraphs, headings, lists, fenced
code, tables, quotes, rules, and bold, emphasis and code within a line. Anything
else is shown as the text it is. Links are never made live: the address is shown
beside the words. All markup is built through markup.h, so nothing in the text
can become a tag.
"""
from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

from .markup import EMPTY, Html, h, join

Block = Tuple[str, int, int, Any]  # kind, first line, last line, what it holds

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$")
_RULE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_ITEM = re.compile(r"^([ \t]*)(?:([-*+])|(\d{1,9})[.)])[ \t]+(.*)$")
_QUOTE = re.compile(r"^ {0,3}>[ \t]?(.*)$")
_DIVIDER = re.compile(r"^\|?[ \t]*:?-+:?(?:[ \t]*\|[ \t]*:?-+:?)*[ \t]*\|?$")  # of a line with its ends stripped
_BAR = re.compile(r"(?<!\\)\|")
# Every span has a ceiling. Without one, a mark that is opened and never closed is looked
# for to the end of the line from each place it opens, and a long line takes minutes.
# A span longer than its ceiling is shown as it was written.
_LINK = r"\[(?P<label>[^\]\n]{1,300})\]\((?P<url>[^)\s]{1,1000})\)"
_INLINE = re.compile(
    r"(?P<tick>`{1,8})(?P<code>.{1,1000}?)(?P=tick)"
    r"|\*\*(?=\S)(?P<bold>.{1,1000}?)(?<=\S)\*\*"
    r"|(?<![\w*])\*(?=[^\s*])(?P<em>[^*\n]+?)(?<=[^\s*])\*(?![\w*])"
    r"|" + _LINK)
_QUIET = ("heading", "rule")  # blocks that say nothing by themselves


def _indent(space: str) -> int:
    return len(space.expandtabs(4))


def _closes(line: str, mark: str) -> bool:
    s = line.strip()
    return len(s) >= len(mark) and not s.strip(mark[0])


def _heading(line: str) -> Optional[Tuple[int, str]]:
    """(level, words) when the line is a heading. Closing marks are dropped: `## Result ##` says "Result"."""
    found = _HEADING.match(line)
    if found is None:
        return None
    words = found.group(2).rstrip()
    bare = words.rstrip("#")
    if bare != words and (not bare or bare[-1] in " \t"):  # "C#" ends in a mark that is part of the name
        words = bare.rstrip()
    return len(found.group(1)), words


def _table_at(lines: List[str], i: int) -> bool:
    return ("|" in lines[i] and i + 1 < len(lines) and "|" in lines[i + 1]
            and _DIVIDER.match(lines[i + 1].strip()) is not None)


def _starts_block(lines: List[str], i: int) -> bool:
    line = lines[i]
    return bool(_FENCE.match(line) or _HEADING.match(line) or _RULE.match(line) or _ITEM.match(line)
                or _QUOTE.match(line) or _table_at(lines, i))


def _cells(line: str) -> List[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [cell.strip().replace("\\|", "|") for cell in _BAR.split(s)]


def _list(lines: List[str], i: int) -> Block:
    first = _ITEM.match(lines[i])
    assert first is not None
    ordered = first.group(3) is not None
    base = _indent(first.group(1))
    items: List[Tuple[int, List[str]]] = []

    def joins(found: Optional["re.Match[str]"]) -> bool:
        return found is not None and (_indent(found.group(1)) > base or (found.group(3) is not None) == ordered)

    last, j, n = i, i, len(lines)
    while j < n:
        line = lines[j]
        found = _ITEM.match(line)
        if not line.strip():
            k = j
            while k < n and not lines[k].strip():
                k += 1
            after = _ITEM.match(lines[k]) if k < n else None
            if k == n or not (joins(after) or (after is None and lines[k][:1] in " \t")):
                break
            j = k
            continue
        if found is not None:
            if not joins(found):
                break
            over = _indent(found.group(1)) - base
            items.append((min(3, max(1, over // 2)) if over > 0 else 0, [found.group(4)]))
        elif line[:1] in " \t":
            items[-1][1].append(line.strip())
        else:
            break
        last = j
        j += 1
    return ("list", i, last, (ordered, int(first.group(3)) if ordered else 1, items))


def _parse(lines: List[str]) -> List[Block]:
    blocks: List[Block] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        fence = _FENCE.match(line)
        heading = _heading(line)
        if fence:
            j = i + 1
            while j < n and not _closes(lines[j], fence.group(1)):
                j += 1
            blocks.append(("code", i, min(j, n - 1), lines[i + 1:j]))
            i = j + 1
        elif heading:
            blocks.append(("heading", i, i, heading))
            i += 1
        elif _RULE.match(line):
            blocks.append(("rule", i, i, None))
            i += 1
        elif _table_at(lines, i):
            j = i + 2
            while j < n and lines[j].strip() and "|" in lines[j]:
                j += 1
            blocks.append(("table", i, j - 1, (_cells(line), [_cells(row) for row in lines[i + 2:j]])))
            i = j
        elif _ITEM.match(line):
            blocks.append(_list(lines, i))
            i = blocks[-1][2] + 1
        elif _QUOTE.match(line):
            j = i
            while j < n and _QUOTE.match(lines[j]):
                j += 1
            blocks.append(("quote", i, j - 1, [_QUOTE.match(q).group(1) for q in lines[i:j]]))  # type: ignore[union-attr]
            i = j
        else:
            j = i + 1
            while j < n and lines[j].strip() and not _starts_block(lines, j):
                j += 1
            blocks.append(("para", i, j - 1, [text.strip() for text in lines[i:j]]))
            i = j
    return blocks


def inline(text: str) -> Html:
    """One line with its bold, emphasis and code marked up."""
    out: List[Html] = []
    pos = 0
    for found in _INLINE.finditer(text):
        out.append(h("%s", text[pos:found.start()]))
        if found.group("code") is not None:
            out.append(h("<code>%s</code>", found.group("code").strip() or found.group("code")))
        elif found.group("bold") is not None:
            out.append(h("<strong>%s</strong>", inline(found.group("bold"))))
        elif found.group("em") is not None:
            out.append(h("<em>%s</em>", inline(found.group("em"))))
        else:
            label, url = found.group("label"), found.group("url")
            out.append(inline(label) if label == url else h("%s (%s)", inline(label), url))
        pos = found.end()
    out.append(h("%s", text[pos:]))
    return join(out)


def _lines(texts: List[str]) -> Html:
    return join((inline(text) for text in texts), "<br>")


def _block(block: Block) -> Html:
    kind, data = block[0], block[3]
    if kind == "para":
        return h("<p>%s</p>", _lines(data))
    if kind == "heading":
        level = 3 if data[0] <= 2 else 4  # the page's own sections are h2
        return h("<h%s>%s</h%s>", level, inline(data[1]), level)
    if kind == "rule":
        return Html("<hr>")
    if kind == "code":
        return h("<pre><code>%s</code></pre>", "\n".join(data))
    if kind == "quote":
        return h("<blockquote>%s</blockquote>", _lines(data))
    if kind == "list":
        ordered, start, items = data
        rows = join(h("<li%s>%s</li>", h(' class="in%s"', depth) if depth else EMPTY, _lines(texts))
                    for depth, texts in items)
        if ordered:
            return h("<ol%s>%s</ol>", h(' start="%s"', start) if start != 1 else EMPTY, rows)
        return h("<ul>%s</ul>", rows)
    header, body = data
    width = len(header)
    return h('<div class="tablewrap"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>',
             join(h("<th>%s</th>", inline(cell)) for cell in header),
             join(h("<tr>%s</tr>", join(h("<td>%s</td>", inline(cell)) for cell in (row + [""] * width)[:width]))
                  for row in body))


def render(text: str) -> Html:
    """The whole text as markup."""
    return join(_block(block) for block in _parse(text.strip("\n").split("\n")))


def outline(text: str) -> List[str]:
    """The text's top-level sections, in order, as plain words.

    Only one level of heading is listed: the highest one, or the one under it when
    the highest is a single title over everything. Lines inside code blocks are
    not headings.
    """
    found: List[Tuple[int, str]] = []
    for block in _parse(text.strip("\n").split("\n")):
        if block[0] == "heading":
            words = re.sub(r"[`*]+", "", re.sub(_LINK, lambda m: m.group("label"), block[3][1])).strip()
            if words:
                found.append((block[3][0], words))
    levels = sorted({level for level, _ in found})
    if not levels:
        return []
    top = levels[0]
    if len(levels) > 1 and sum(1 for level, _ in found if level == top) == 1:
        top = levels[1]
    return [words for level, words in found if level == top]


def _cut(line: str, cap: int) -> str:
    """The line up to `cap`: ended at a sentence when one stops in its second half, else at a word, marked."""
    piece = line[:cap]
    stop = max(piece.rfind(". "), piece.rfind("? "), piece.rfind("! "))
    if stop >= cap // 2:
        return piece[:stop + 1]
    space = piece.rfind(" ")
    return (piece[:space] if space >= cap // 2 else piece).rstrip() + "…"


def opening(text: str, cap: int = 360) -> Tuple[str, str]:
    """(how the text opens, everything after that), both as the text was written.

    The opening is whole blocks up to about `cap` characters and never ends on a
    heading. When the first block with something to say is longer than that by
    itself, it keeps the lines that fit, or the start of its first line.
    """
    lines = text.strip("\n").split("\n")
    blocks = _parse(lines)
    taken: List[Block] = []
    size = said = 0
    too_long = False
    for block in blocks:
        length = sum(len(line) + 1 for line in lines[block[1]:block[2] + 1]) - 1
        if said and size + length > cap:
            break
        taken.append(block)
        size += length
        if block[0] not in _QUIET:
            said += 1
            too_long = size > cap
    while len(taken) > 1 and taken[-1][0] in _QUIET:
        taken.pop()
    if not taken:
        return "", ""
    first, stop = taken[-1][1], taken[-1][2] + 1
    if too_long:
        budget = max(40, cap - sum(len(line) + 1 for line in lines[:first]))
        used = fit = 0
        for line in lines[first:stop]:
            if used + len(line) > budget:
                break
            used += len(line) + 1
            fit += 1
        if not fit:
            return ("\n".join(lines[:first] + [_cut(lines[first], budget)]).strip("\n"),
                    "\n".join(lines[first:]).strip("\n"))
        stop = first + fit
    return "\n".join(lines[:stop]).rstrip(), "\n".join(lines[stop:]).strip("\n")
