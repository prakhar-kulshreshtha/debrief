"""Markup that is safe by construction.

Every piece of the page is built with `h`, which escapes each value unless it is
already `Html`, that is, unless it was itself built here. Text from a transcript
can therefore never become a tag or an attribute, whatever it contains.
"""
from __future__ import annotations

import html
from typing import Any, Iterable


class Html(str):
    """Markup that is already safe to place in the page."""

    __slots__ = ()


def _safe(value: Any) -> str:
    return value if isinstance(value, Html) else html.escape(str(value), quote=True)


def h(template: str, *values: Any) -> Html:
    """Fill a markup template, escaping every value that is not already Html."""
    return Html(template % tuple(_safe(v) for v in values))


def join(parts: Iterable[Any], sep: str = "") -> Html:
    """The parts one after another, each escaped unless already Html. `sep` is markup, used as given."""
    return Html(sep.join(_safe(p) for p in parts))


EMPTY = Html("")
