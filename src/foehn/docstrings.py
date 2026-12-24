"""Filling a public docstring's placeholders from the tables it would otherwise retype.

``help(foehn.load)`` and an MCP tool's description are what a caller reads. A list of values
copied into them would go out of date, so it is filled in from the table that defines it.

Below both front ends, and imports nothing of foehn's.
"""

from __future__ import annotations

from collections.abc import Callable
from string import Template
from typing import TypeVar

F = TypeVar("F")


def renders(**fragments: str) -> Callable[[F], F]:
    """Fill a docstring's ``$name`` placeholders before anything reads it.

    Spelled ``$name`` rather than ``{name}`` so a docstring stays free to contain
    a brace. Where a registration decorator is involved this must sit *below* it,
    so the finished text is what registers.
    """

    def apply(fn: F) -> F:
        if fn.__doc__:  # python -OO strips docstrings
            fn.__doc__ = Template(fn.__doc__).safe_substitute(**fragments)
        return fn

    return apply


__all__ = ["renders"]
