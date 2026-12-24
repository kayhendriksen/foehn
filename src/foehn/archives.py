"""Reading a ZIP MeteoSwiss published, without trusting what is inside it.

A size cap against decompression bombs and a check on member paths. The download paths
extract to :term:`Bronze`, and the load path reads members in memory.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)


# Cap on the declared decompressed size, well above the largest real archive (indoor
# scenarios). Checking the headers is enough: zipfile enforces each declared size on read.
_MAX_ZIP_EXTRACT_BYTES = 10 * 1024**3  # 10 GiB


def check_zip_size(zf: zipfile.ZipFile, source: str) -> None:
    """Raise ValueError if the archive declares more decompressed bytes than the cap.

    Separate from :func:`safe_extract` for the load path, which extracts nothing.
    """
    total = sum(m.file_size for m in zf.infolist())
    if total > _MAX_ZIP_EXTRACT_BYTES:
        raise ValueError(
            f"ZIP {source!r} declares {total / 1e9:.1f} GB decompressed "
            f"(cap {_MAX_ZIP_EXTRACT_BYTES / 1e9:.0f} GB) — refusing to extract."
        )


def safe_extract(zip_path: Path, out_dir: Path) -> int:
    """Extract a ZIP after validating total size and member paths. Returns member count."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        check_zip_size(zf, zip_path.name)
        resolved_out_dir = out_dir.resolve()
        for member in zf.infolist():
            target = (resolved_out_dir / member.filename).resolve()
            # Compared as paths, since Windows separates them with a backslash.
            if target == resolved_out_dir or not target.is_relative_to(resolved_out_dir):
                raise ValueError(f"Unsafe path in ZIP: {member.filename!r}")
        zf.extractall(out_dir)
        return len(zf.namelist())
