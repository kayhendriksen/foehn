"""Where foehn's files live.

One module owns the layout — **Bronze**, Parquet, Zarr and the two state files —
and one rule resolves its root: the caller's argument, else ``$FOEHN_DATA_DIR``,
else ``./data/meteoswiss``.

Before this, ``Path.cwd() / "data" / "meteoswiss"`` was written at seven call
sites and only one of them — the CLI — read the environment variable, so the
same environment sent ``foehn download`` and ``foehn.download()`` to different
directories. ``data_dir / "bronze"`` was written at more sites still, and the
ETag store was placed at whatever ``output_dir.parent`` a caller happened to
pass: give the download path an arbitrary output directory and its state landed
a level above that, rather than in the workspace it belonged to.

Sits below everything and imports nothing of foehn's. The public functions keep
taking ``data_dir=`` and build one of these; everything inside foehn takes the
:class:`Workspace` itself, so no module below the seam derives a path from
another path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

DATA_DIR_ENV = "FOEHN_DATA_DIR"
"""Environment variable naming the workspace root."""

DEFAULT_ROOT = ("data", "meteoswiss")
"""Relative to the current working directory, when nothing else says otherwise."""


def user_cache_root() -> Path:
    """The per-user cache directory, for a process that has no working directory of its own.

    An MCP server is started wherever its client likes — often ``/``, where
    nothing can be written — so the working-directory default sent its grid
    downloads somewhere unwritable or unexpected. Follows each platform's
    convention, as ``platformdirs`` would, without depending on it.
    """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "foehn" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "foehn"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "foehn"


def _slug(match: str | None, variables: tuple[str, ...] | None = None) -> str:
    """A readable fragment plus the exact filter's identity, safe on every filesystem."""
    if variables is None:
        readable, identity, domain = match or "", match or "", b""
    else:
        readable = "_".join([match or "", *variables])
        # A domain of its own, so no ``match`` can name the same store.
        identity, domain = json.dumps([match, variables]), b"variables"
    readable = re.sub(r"[^0-9A-Za-z]+", "_", readable).strip("_")[:64] or "match"
    # Delimiters matter to substring matching: ``tas`` also selects tasmax,
    # whereas ``_tas_`` does not. A digest preserves that distinction, including
    # case on case-insensitive filesystems, without allowing path separators.
    digest = hashlib.blake2b(identity.encode("utf-8"), digest_size=16, person=domain).hexdigest()
    return f"{readable}__{digest}"


@dataclass(frozen=True)
class Workspace:
    """One data directory, and every path foehn derives from it."""

    root: Path

    @classmethod
    def resolve(cls, data_dir: Path | str | None = None) -> Workspace:
        """Build a workspace: explicit argument wins, then the environment, then the default.

        The one rule. A caller that passes ``data_dir`` is answered exactly; a
        caller that passes nothing gets ``$FOEHN_DATA_DIR`` whether it reached
        foehn through the CLI or through the Python API.

        A leading ``~`` is expanded to the home directory in both, since neither
        an MCP client config nor a Python string passes through a shell that
        would expand it first.

        Resolved (symlinks followed, ``.``/``..`` collapsed) so that two spellings
        of the same directory — a relative path here, an absolute or symlinked one
        there — produce the same root. Every ownership and cache lock foehn takes
        is filed under a path derived from this one; leaving it unresolved lets a
        process lock against itself the moment it opens the same directory twice
        under different spellings.
        """
        if data_dir is not None:
            return cls(Path(data_dir).expanduser().resolve())
        env_dir = os.environ.get(DATA_DIR_ENV)
        if env_dir:
            return cls(Path(env_dir).expanduser().resolve())
        return cls(Path.cwd().joinpath(*DEFAULT_ROOT).resolve())

    def bronze(self, dataset: str | None = None) -> Path:
        """The raw download cache, or one dataset's folder inside it."""
        base = self.root / "bronze"
        return base if dataset is None else base / dataset

    def parquet(self, dataset: str | None = None) -> Path:
        """The Parquet output tree, or one dataset's folder inside it."""
        base = self.root / "parquet"
        return base if dataset is None else base / dataset

    def zarr(self, dataset: str, match: str | None = None, variables: str | list[str] | None = None) -> Path:
        """The store path for *dataset*, narrowed by *match* and *variables* where given.

        The name encodes both so two filtered slices of one collection do not
        overwrite each other. The order and repetition of *variables* do not
        change what is stored, so they do not change the name. Takes the facts
        the name is made of rather than a finished name: how they are spelled is
        this module's rule.
        """
        name = dataset
        if match is not None or variables is not None:
            names = {variables} if isinstance(variables, str) else variables
            name = f"{dataset}__{_slug(match, None if names is None else tuple(sorted(set(names))))}"
        return self.root / "zarr" / f"{name}.zarr"

    @property
    def etags(self) -> Path:
        """The ETag store. A property of the workspace, not of a download's output directory."""
        return self.root / "_etags.json"

    @property
    def last_run(self) -> Path:
        """The incremental cursor the CLI advances only after a fully clean run."""
        return self.root / "_last_run.json"

    @property
    def state_lock(self) -> Path:
        """The short-lived lock serializing Run state transitions."""
        return self.root / ".foehn-state.lock"


__all__ = ["DATA_DIR_ENV", "DEFAULT_ROOT", "Workspace", "user_cache_root"]
