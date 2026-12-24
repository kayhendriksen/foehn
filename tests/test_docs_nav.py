"""The nav in mkdocs.yml and the pages in docs/ match.

``zensical build --strict`` reports neither a page missing from the nav nor a
nav entry without a page.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def _nav_pages(entry: list | dict | str) -> Iterator[str]:
    if isinstance(entry, str):
        if "://" not in entry:
            yield entry
        return
    for child in entry.values() if isinstance(entry, dict) else entry:
        yield from _nav_pages(child)


def test_the_nav_lists_every_page():
    yaml = pytest.importorskip("ruamel.yaml", reason="strict YAML parser not installed")
    config = yaml.YAML(typ="safe").load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    pages = {path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*.md")}

    # docs/agents/ holds local notes; mkdocs.yml excludes it from the site.
    assert set(_nav_pages(config["nav"])) == {page for page in pages if not page.startswith("agents/")}
