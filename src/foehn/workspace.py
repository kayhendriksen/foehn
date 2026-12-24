"""Where foehn's files live.

The layout of **Bronze**, Parquet, Zarr and the two state files, and the one rule for its root:
the caller's argument, else ``$FOEHN_DATA_DIR``, else ``./data/meteoswiss``.

Imports nothing of foehn's. The public functions take ``data_dir=`` and build a
:class:`Workspace`, which everything inside foehn takes.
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

    An MCP client can start its server anywhere, often in ``/``, where nothing can be written.
    Follows each platform's convention, as ``platformdirs`` does.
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
    # ``tas`` also selects tasmax, and ``_tas_`` does not. The digest keeps such matches apart,
    # also where file names ignore case.
    digest = hashlib.blake2b(identity.encode("utf-8"), digest_size=16, person=domain).hexdigest()
    return f"{readable}__{digest}"


@dataclass(frozen=True)
class Workspace:
    """One data directory, and every path foehn derives from it."""

    root: Path

    @classmethod
    def resolve(cls, data_dir: Path | str | None = None) -> Workspace:
        """Build a workspace: explicit argument wins, then the environment, then the default.

        The same for the command line and the Python API. A leading ``~`` is expanded, since not
        every caller goes through a shell.

        Symlinks and ``..`` are resolved, so that two spellings of a directory give one root.
        Locks are filed under it, and a process could otherwise wait for itself.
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
        overwrite each other. The order and repetition of *variables* change neither what is
        stored nor the name.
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
